# Copyright (c) 2026-2027 zh
"""双雷达按 10 Hz 扫描，延迟送达，逐格保留最近有效观测时间。"""

import torch

from ..go2_supermimic.mdp import a2_perception as lidar
from ..go2_supermimic.mdp.state_spec import ELAPSED_TIME
from ..go2_supermimic.rl.a2_tgi_imagination import ImaginedLidar, replace_map

CELLS = lidar.GRID_CELLS
MAP_SHAPE = (3, lidar.NX, lidar.NY)
MAP_SIZE = 2*CELLS+4
DELAY = .04


def grid_xy(device):
    ix, iy = torch.meshgrid(torch.arange(lidar.NX, device=device),
                            torch.arange(lidar.NY, device=device), indexing="ij")
    return torch.stack((ix*lidar.RESOLUTION+lidar.X_MIN, iy*lidar.RESOLUTION+lidar.Y_MIN), -1).reshape(1, -1, 2)


def read_grid(cache, pos, yaw, grid, clock):
    """在指定重力对齐坐标系读取上一已发布地图，禁止越界夹取邻近已知值。"""
    z, stamps, origin, heading = cache.split((CELLS, CELLS, 3, 1), -1)
    world = pos[:, None, :2]+lidar.yaw_transform(grid.expand(len(pos), -1, -1), yaw[:, None])
    local = lidar.yaw_transform(world-origin[:, None, :2], -heading)
    ix = ((local[..., 0]-lidar.X_MIN)/lidar.RESOLUTION).round().long()
    iy = ((local[..., 1]-lidar.Y_MIN)/lidar.RESOLUTION).round().long()
    ids = (ix*lidar.NY+iy).clamp(0, CELLS-1)
    t = stamps.gather(1, ids)
    valid = ((ix >= 0) & (ix < lidar.NX) & (iy >= 0) & (iy < lidar.NY)
             & (t >= 0) & (t <= clock[:, None]+1.e-5) & (clock[:, None]-t <= lidar.MAX_AGE+1.e-5))
    return z.gather(1, ids)+(origin[:, 2:3]-pos[:, 2:3]), t, valid


class RollingMap:
    def setup_lidar(self, start):
        self.map_memory = slice(start, start+lidar.MAP_WIDTH)
        self.cache = slice(self.map_memory.stop, self.map_memory.stop+MAP_SIZE)
        self.grid = grid_xy(self.device)
        self.imagined = None
        return self.cache.stop

    @torch.no_grad()
    def deliver(self, memory):
        pending, cache = memory[:, self.map_memory], memory[:, self.cache]
        clock = memory[:, ELAPSED_TIME]
        ready = (pending[:, -1] >= 0) & (clock-pending[:, -1] >= DELAY-.0001)
        ids = ready.nonzero().flatten()
        if not len(ids):
            return
        values, pos, yaw, stamp = pending[ids].split((CELLS, 3, 1, 1), -1)
        old, times, valid = read_grid(cache[ids], pos, yaw[:, 0], self.grid, clock[ids])
        fresh = values != lidar.UNKNOWN
        heights = torch.where(fresh, values, torch.where(valid, old, lidar.UNKNOWN))
        stamps = torch.where(fresh, stamp, torch.where(valid, times, -1.))
        cache[ids] = torch.cat((heights, stamps, pos, yaw), -1)
        pending[ids, -1] = -1.

    @torch.no_grad()
    def map_tensor(self, state):
        clock = state.memory[:, ELAPSED_TIME]
        grid = torch.where(state.command[:, :1, None] < 0, -self.grid, self.grid)
        z, t, valid = read_grid(state.memory[:, self.cache], self.world_position(state),
                               self.yaw(state), grid, clock)
        age = ((clock[:, None]-t)/lidar.MAX_AGE).clamp(0., 1.)
        return torch.stack((torch.where(valid, z.clamp(-1.5, 1.5), 0.), valid.float(),
                            torch.where(valid, age, 1.)), 1).reshape(-1, *MAP_SHAPE)

    def imagine_lidar(self, state):
        with torch.no_grad():
            ticks = (state.memory[:, ELAPSED_TIME]/self.dt).round().long()
            ids = (ticks % round(lidar.SCAN_PERIOD/self.dt) == 0).nonzero().flatten()
            if not len(ids):
                return state
            if self.imagined is None:
                self.imagined = ImaginedLidar(self, min(128, len(state.data)))
            pending = self.imagined.capture(state, ids)
        return replace_map(state, self.map_memory, pending)
