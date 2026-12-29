# Copyright (c) 2026-2027 zh
"""以 MPC 首棱为局部原点，真实碰撞、两路雷达和 TGI 共用薄板几何。"""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.terrains import BoxFlatTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from ..go2_supermimic.mdp.terrains import TerrainMap
from ..go2_supermimic.rl.a2_tgi_geometry import Geometry
from .course import LANDING, PLATE_WIDTH, THICKNESS

SIZE = (32., 8.)


@dataclass(frozen=True)
class Flight:
    rise: float
    tread: float
    count: int

    def __post_init__(self):
        if not 0 <= self.count <= 40 or (self.count and not (0 < self.rise <= .23 and 0 < self.tread <= .30)):
            raise ValueError("Invalid expert geometry")
        if self.count * self.tread + LANDING > SIZE[0]/2:
            raise ValueError("Expert geometry exceeds terrain tile")

    def boxes(self):
        """最下层地板、各踏板和独立顶台，依次返回中心和半尺寸。"""
        run = self.count * self.tread
        yield (run/2, 0., -.05), (run/2+LANDING, 2., .05)
        for i in range(self.count):
            yield ((i+.5)*self.tread, 0., (i+1)*self.rise-THICKNESS/2), (self.tread/2, PLATE_WIDTH/2, THICKNESS/2)
        if self.count:
            yield (run+LANDING/2, 0., self.count*self.rise-THICKNESS/2), (LANDING/2, PLATE_WIDTH/2, THICKNESS/2)


@dataclass(kw_only=True)
class StairTile(BoxFlatTerrainCfg):
    flights: tuple

    def function(self, difficulty, spec, rng):
        flight = self.flights[round(difficulty*(len(self.flights)-1))]
        origin = np.array([self.size[0]/2, self.size[1]/2, 0.])
        geoms = []
        for center, size in flight.boxes():
            geom = spec.body("terrain").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=origin+center, size=size, friction=(.6, .005, .0001), contype=2, conaffinity=1, condim=3)
            geoms.append(TerrainGeometry(geom=geom))
        return TerrainOutput(origin=origin, geometries=geoms)


class Map(TerrainMap):
    def __init__(self, cfg, flights):
        self.flights = flights
        super().__init__(cfg)

    def make_generator(self, cfg):
        return TerrainGeneratorCfg(seed=cfg.seed, size=SIZE, num_rows=len(self.flights),
            num_cols=1, curriculum=True, border_width=0., color_scheme="none",
            difficulty_range=(0., 1.), sub_terrains={"open": StairTile(proportion=1., flights=self.flights)})


class Surface:
    def __init__(self, terrain):
        self.map = terrain
        device = terrain.origins.device
        self.origins = terrain.origins[:, 0]
        self.layouts = torch.tensor([(f.count, f.rise, f.tread if f.count else .20)
                                     for f in terrain.flights], device=device, dtype=torch.float32)
        self.boxes = self.layouts.new_zeros((terrain.rows, 42, 2, 3))
        for i, flight in enumerate(terrain.flights):
            boxes = self.layouts.new_tensor(list(flight.boxes()))
            self.boxes[i, :len(boxes)] = boxes

    def local(self, points):
        row = ((points[..., 0]-self.origins[0, 0])/SIZE[0]).round().long().clamp(0, self.map.rows-1)
        return row, points-self.origins[row, :points.shape[-1]]

    def height_unchecked(self, xy):
        row, local = self.local(xy)
        x, y = local.unbind(-1)
        count, rise, tread = self.layouts[row].unbind(-1)
        level = torch.minimum(count, (x/tread).floor().clamp_min(-1)+1)
        return torch.where((y.abs() <= PLATE_WIDTH/2) & (x <= count*tread+LANDING), level*rise, 0.)


class StairGeometry(Geometry):
    """按盒体有符号距离选择最近表面，保留独立顶台、板底和板间空隙。"""

    def __init__(self, task):
        super().__init__(task)
        self.terrain_dim += 36

    @torch.no_grad()
    def _field(self, points):
        row, local = self.surface.local(points)
        # 先找最近的踏板；所有踏板横向尺寸相同。仅对胜出板和地面计算完整法向。
        boxes = self.surface.boxes
        x, _, z = local.unbind(-1)
        slab = boxes[:, 1:]
        dx = ((x[..., None]-slab[row, :, 0, 0]).abs()-slab[row, :, 1, 0]).relu()
        dz = ((z[..., None]-slab[row, :, 0, 2]).abs()-THICKNESS/2).relu()
        k = (dx.square()+dz.square()).masked_fill_(slab[row, :, 1, 0] == 0, torch.inf).argmin(-1)+1
        candidates = torch.stack((boxes[row, 0], boxes[row, k]), -3)
        center, half = candidates.unbind(-2)
        delta = local[..., None, :]-center
        gap = delta.abs()-half
        outside = gap.relu()
        distances = outside.norm(dim=-1)+gap.amax(-1).clamp_max(0.)
        distances.masked_fill_(half[..., 0] == 0, torch.inf)
        nearest = distances.argmin(-1, keepdim=True)
        distance = distances.gather(-1, nearest).squeeze(-1)
        axis = torch.zeros_like(gap).scatter_(-1, gap.argmax(-1, keepdim=True), 1.)
        normal = torch.where((distances <= 0)[..., None], axis, torch.nn.functional.normalize(outside, dim=-1))
        normal *= torch.where(delta < 0, -1., 1.)
        return distance, normal.gather(-2, nearest[..., None].expand(*nearest.shape, 3)).squeeze(-2)

    @torch.no_grad()
    def _unsupported(self, foot_pts):
        h = self.surface.height_unchecked(foot_pts)
        return torch.sigmoid(((h-h[..., 4:5]).abs()-.03)/.01).mean(-1)

    def context(self, state, S):
        features = super().context(state, S)
        motor = state.memory[:, self.task.motor_slot]
        features["tf"] = torch.cat((features["tf"], motor), -1)
        return features
