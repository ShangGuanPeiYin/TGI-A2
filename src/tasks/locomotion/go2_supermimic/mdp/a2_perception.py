# Copyright (c) 2026-2027 zh
"""内容：将机身双雷达首回波栅格化，在四个预测落足点周围读取可见高程。"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.third_party.watch_your_step.labels import compute_strictly_future_contact_positions
from src.third_party.watch_your_step.model import FootPredictor, NormalizedFootPredictor

from .reference_state import CONTACT_FOUND, FEET, FOOT_CONTACT_FORCE, POSE

# 栅格以最近一次扫描时的机身航向为 x 轴，按 x、y 排列。
SEMANTIC_ID = "a2_official_wys_4feet_open_stair_v2"
NX, NY, RESOLUTION = 21, 15, .075
X_MIN, Y_MIN = -.675, -.525
GRID_CELLS = NX * NY
UNKNOWN = -4.
# 传感器记忆含相对高程、采集时 x/y/z/yaw 和回合内时间戳。
MAP_WIDTH = GRID_CELLS + 5
PATCH_WIDTH = 4 * 25
OBS_TERMS = (8, PATCH_WIDTH, PATCH_WIDTH, 1)
SCAN_PERIOD = .10
MAX_AGE = .40
# 5 N 约为 A2 名义单足静载的 5%；1.5 是训练中足端滑动摩擦系数的上界。
MIN_SUPPORT_N = 5.
MAX_SIDE_FRICTION = 1.5


def observation_semantics(route_tracking):
    return SEMANTIC_ID + "_route_v1" if route_tracking else SEMANTIC_ID


def configure_perception(cfg):
    route_width = 3 * int(cfg.experiment.route_tracking)
    cfg.env.num_critic_obs = cfg.env.num_privileged_obs = 262 + route_width + 2 * int(cfg.terrain.tgi)
    cfg.env.num_observations = 45 + 2 * int(cfg.experiment.actor_phase) + sum(OBS_TERMS) + route_width
    cfg.env.num_obs = cfg.env.num_observations * cfg.env.num_obs_history


@dataclass
class DualLidarPattern:
    """双雷达的虚拟外参及扇形束，前后各从同一物理光心发出；实际部署须标定。"""

    def generate_rays(self, mj_model, device):
        del mj_model
        azimuth = torch.deg2rad(torch.linspace(-105., 105., 31, device=device))
        elevation = torch.deg2rad(torch.linspace(-76., -18., 10, device=device))
        az, el = torch.meshgrid(azimuth, elevation, indexing="ij")
        front = torch.stack((az.cos() * el.cos(), az.sin() * el.cos(), el.sin()), -1).reshape(-1, 3)
        rear = front * front.new_tensor([-1., -1., 1.])
        origins = torch.cat((front.new_tensor([.32, 0., .11]).expand_as(front),
                             front.new_tensor([-.32, 0., .11]).expand_as(rear)))
        return origins.contiguous(), torch.cat((front, rear))


def a2_lidar_sensors():
    from mjlab.sensor import RayCastSensorCfg
    from mjlab.sensor.builtin_sensor import ObjRef

    # 地形组0与机器人碰撞组3同时阻挡光束；机腿首回波在栅格化前剔除。
    return (RayCastSensorCfg(name="a2_lidar", frame=ObjRef(type="body", name="base_link", entity="robot"),
                             pattern=DualLidarPattern(), ray_alignment="base", include_geom_groups=(0, 3),
                             exclude_parent_body=True, max_distance=3.0),)


def yaw_transform(xy, yaw):
    c, s = yaw.cos(), yaw.sin()
    x, y = xy.unbind(-1)
    return torch.stack((c*x - s*y, s*x + c*y), -1)


def pointcloud_map(hits, valid, base_pos, yaw, stamp):
    """高度取同一格中最高的可支撑首回波；未观测格保持独立的未知标识。"""
    relative = hits - base_pos[:, None]
    xy = yaw_transform(relative[..., :2], -yaw[:, None])
    ix = ((xy[..., 0] - X_MIN) / RESOLUTION).round().long()
    iy = ((xy[..., 1] - Y_MIN) / RESOLUTION).round().long()
    keep = valid & (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    index = ix.clamp(0, NX-1) * NY + iy.clamp(0, NY-1)
    values = torch.where(keep, relative[..., 2], UNKNOWN)
    grid = hits.new_full((len(hits), GRID_CELLS), UNKNOWN)
    grid.scatter_reduce_(1, index, values, reduce="amax", include_self=True)
    return torch.cat((grid, base_pos, yaw[:, None], stamp[:, None]), -1)


class FootholdPredictor(nn.Module):
    """首次拟合前采用固定足点，拟合后直接使用官方归一化网络。"""

    def __init__(self, nominal_xy):
        super().__init__()
        self.register_buffer("nominal_xy", nominal_xy.reshape(1, 4, 2).clone())
        self.register_buffer("ready", torch.tensor(False))
        self.normalized = NormalizedFootPredictor(FootPredictor(45, 8), torch.zeros(45), torch.ones(45))

    def forward(self, observation):
        if self.ready:
            return self.normalized(observation)
        return self.nominal_xy.reshape(1, 8).expand(observation.shape[0], 8)


def supporting_feet(physical):
    # netforce 为足对地形施加的世界系力；顶面承重对应负 z。
    force = physical[..., FOOT_CONTACT_FORCE].unflatten(-1, (4, 3))
    load = -force[..., 2]
    horizontal = force[..., :2].norm(dim=-1)
    return (physical[..., CONTACT_FOUND] >= .5) & (load >= MIN_SUPPORT_N) & (load > MAX_SIDE_FRICTION * horizontal)


def support_latch(physical, previous):
    """已承重的接触在卸载时保持，直到该足真正离开地形。"""
    return supporting_feet(physical) | ((physical[..., CONTACT_FOUND] >= .5) & previous.bool())


def foothold_labels_with_events(physical, done, support_latch, *, max_steps=None):
    """返回每一帧、每只脚的下一落点；done[t] 是从 t 到 t+1 的重置边界。"""
    pose = physical[..., POSE]
    feet = physical[..., FEET].unflatten(-1, (4, 3))
    # A2 的 Actor 消费航向系坐标；向官方 world_to_root 传入纯 yaw 根姿态。
    base = torch.cat((pose[..., :2], physical[..., -1:]), -1)
    yaw = pose[..., 2]
    root = torch.cat((base, torch.stack(((yaw/2).cos(), torch.zeros_like(yaw),
                                         torch.zeros_like(yaw), (yaw/2).sin()), -1)), -1)
    world_xy = base[..., None, :2] + yaw_transform(feet[..., :2], yaw[..., None])
    world_z = base[..., None, 2:3] + feet[..., 2:3]
    # 官方 API 接收每足 7 维姿态。标签只读取其中的位置，附单位四元数。
    quaternion = physical.new_tensor([1., 0., 0., 0.]).expand(*feet.shape[:-1], 4)
    foot_pose = torch.cat((world_xy, world_z, quaternion), -1).flatten(-2)
    positions = compute_strictly_future_contact_positions(support_latch, root, foot_pose, done)
    xy = positions.unflatten(-1, (4, 3))[..., :2]

    # 上游用片段末帧的足端位置初始化目标。只保留同一回合中确实出现的后继承重事件。
    steps = physical.shape[1]
    time = torch.arange(steps, device=physical.device)
    starts = support_latch[:, 1:] & (~support_latch[:, :-1] | done[:, :-1, None])
    next_step = torch.where(starts, time[None, 1:, None], steps)
    sentinel = torch.full_like(support_latch[:, :1], steps, dtype=torch.long)
    next_step = torch.cat((next_step, sentinel), 1).flip(1).cummin(1).values.flip(1)
    last_valid = torch.where(done, time, steps-1).flip(1).cummin(1).values.flip(1)
    if max_steps is not None:
        last_valid = torch.minimum(last_valid, time + max_steps)
    return xy, next_step <= last_valid[..., None], next_step


def foothold_training_labels(physical, done, support_latch, *, max_steps=None):
    xy, valid, _ = foothold_labels_with_events(physical, done, support_latch, max_steps=max_steps)
    return xy, valid


def touchdown_supervision(predictor, observation, initial, targets, valid, initial_support):
    """测量单个决策窗口，用连续采集时的初始承重历史消除切窗歧义。"""
    physical = torch.cat((initial[:, None], targets), 1)
    visible_support = torch.cat((initial_support[:, None].bool(), supporting_feet(targets)), 1)
    time = torch.arange(physical.shape[1], device=physical.device)[None, :, None]
    last_load = torch.where(visible_support, time, -1).cummax(1).values
    last_air = torch.where(physical[..., CONTACT_FOUND] < .5, time, -1).cummax(1).values
    latched = last_load > last_air
    done = torch.cat((~valid, torch.zeros_like(valid[:, :1])), 1)
    locations, masks = foothold_training_labels(physical, done, latched)
    labels, mask = locations[:, 0], masks[:, 0]
    prediction = predictor(observation).reshape(-1, 4, 2)
    count = mask.sum()
    error = F.huber_loss(prediction, labels, reduction="none", delta=.01).mean(-1)
    loss = (error * mask).sum() / count.clamp_min(1)
    error_m = ((prediction.detach()-labels).norm(dim=-1) * mask).sum() / count.clamp_min(1)
    return loss, count, error_m


def patch_coverage(frame):
    """按当前真实策略输入中的可见性通道计算覆盖比例。"""
    return frame[..., -(PATCH_WIDTH+1):-1].mean()


def foothold_scan(map_memory, centers, offsets, pos, yaw, time):
    """在缓存扫描坐标系取样；想象和播放依赖相同的历史扫描，不渲染未知地面。"""
    grid = map_memory[:, :GRID_CELLS]
    source_pos, source_yaw, stamp = map_memory[:, -5:-2], map_memory[:, -2], map_memory[:, -1]
    world = pos[:, None, :2] + yaw_transform(centers.reshape(-1, 4, 2), yaw[:, None])
    local = yaw_transform(world - source_pos[:, None, :2], -source_yaw[:, None])
    # 与官方窗口一致：中心对齐采集地图格心，再沿地图坐标轴叠加整数偏移。
    anchor_x = ((local[..., 0] - X_MIN) / RESOLUTION).round().long()
    anchor_y = ((local[..., 1] - Y_MIN) / RESOLUTION).round().long()
    ix = anchor_x[..., None] + offsets[..., 0].long()
    iy = anchor_y[..., None] + offsets[..., 1].long()
    index = ix.clamp(0, NX-1) * NY + iy.clamp(0, NY-1)
    measured = grid.gather(1, index.flatten(1)).reshape_as(index)
    valid = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (measured != UNKNOWN)
    age = (time-stamp).clamp_min(0.)
    valid = valid & (age <= MAX_AGE)[:, None, None] & (stamp >= 0.)[:, None, None]
    height = measured + (source_pos[:, 2]-pos[:, 2])[:, None, None]
    return torch.cat((centers, torch.where(valid, height.clamp(-1.5, 1.5), 0.).flatten(1),
                      valid.to(height.dtype).flatten(1), (age/MAX_AGE).clamp_max(1.)[:, None]), -1)
