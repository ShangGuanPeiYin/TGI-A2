# Copyright (c) 2026-2027 zh
"""内容：生成 A2 路线的物理碰撞面，并提供保留板下空间的可微几何查询。"""

from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch
from mjlab.terrains import BoxFlatTerrainCfg, HfRandomUniformTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import TerrainGeometry

from .a2_course import APPROACH, COUNT, FLAT_GOAL, HALF_WIDTH, RISES, THICKNESS, TREADS
from .terrains import PlaneSurface, TerrainMap, TerrainSurface


V2_RISES = (.04, .05, .06, .07, .08, .10, .11, .14, .17, .20)
V2_TREADS = (.34, .33, .32, .32, .31, .29, .28, .25, .225, .20)
# 每行定义一条路线，连续楼梯只有一段，不插入水平平台。
V4_LAYOUTS = ((3, 3), (6,), (8,), (3, 3), (4, 2), (2, 4), (8,), (40,))
V4_RISES = (.08, .14, .17, .20, .20, .20, .20, .20)
V4_TREADS = (.31, .25, .225, .20, .20, .20, .20, .20)


# V5 低台阶复用原混合课程的高度与踏深，20 cm 各布局保持原顺序。
V5_LAYOUTS = ((3, 3),) * 7 + V4_LAYOUTS[1:]
V5_RISES = V2_RISES[:7] + V4_RISES[1:]
V5_TREADS = V2_TREADS[:7] + V4_TREADS[1:]


# 前 18 行保留原 V6 编号，续训在末尾追加 12、13 cm 连续六级。
V6_LAYOUTS = V5_LAYOUTS + ((30,), (3, 3), (8,), (30,), (6,), (6,))
# 在旧 20 行之后添加过渡梯，原快照沿用前缀与行号。
V6_RISES = V5_RISES + (.20, .22, .22, .22, .12, .13, .09, .15, .16, .18, .19)
V6_TREADS = V5_TREADS + (.20,) * 4 + (.27, .26, .30, .24, .235, .215, .21)


def stair_dimensions(cfg):
    if cfg.course_v6:
        return V6_RISES[:cfg.core_rows], V6_TREADS[:cfg.core_rows]
    if cfg.v5_full:
        return V5_RISES, V5_TREADS
    if cfg.course_v4:
        return V4_RISES, V4_TREADS
    return (V2_RISES, V2_TREADS) if cfg.course_v2 else (RISES, TREADS)


def stair_layouts(cfg):
    if cfg.course_v6:
        if cfg.core_rows not in ((20, 25) if cfg.trot_course else (18, 20)):
            raise ValueError("Unexpected V6 terrain row count")
        if cfg.trot_course:
            # 保留旧行号和 3+3 复习行。低阶连续，原 4+2 行改为 20 级。
            layouts = V6_LAYOUTS[:4] + ((6,),) * 3 + V6_LAYOUTS[7:10] + ((20,),) + V6_LAYOUTS[11:]
            return (layouts + ((6,), (6,), (6,), (8,), (8,)))[:cfg.core_rows]
        return V6_LAYOUTS[:cfg.core_rows]
    if cfg.v5_full:
        return V5_LAYOUTS
    return V4_LAYOUTS if cfg.course_v4 else (tuple(cfg.stair_flight_steps),) * len(stair_dimensions(cfg)[0])


def course_segments(cfg, device):
    dimensions = stair_dimensions(cfg)
    layouts = stair_layouts(cfg)
    segments = [[stair_segments(level, flights, cfg.stair_landing_m, cfg.patch_size_m[0]/2,
                                down, dimensions) for level, flights in enumerate(layouts)] for down in (False, True)]
    # 保留真正的出口为最后一段。补齐段不含任何点，和出口同高，不增加跨缘高度。
    width = max(map(len, segments[0]))
    for direction in segments:
        for row in direction:
            x, _, z = row[-1]
            row[-1:-1] = [(x, x, z)] * (width - len(row))
    return torch.tensor(segments, device=device, dtype=torch.float32)


@dataclass(kw_only=True)
class RoughApproachCfg(HfRandomUniformTerrainCfg):
    def function(self, difficulty, spec, rng):
        output = super().function(difficulty, spec, rng)
        field = output.geometries[0].hfield
        heights = np.array(field.userdata).reshape(field.nrow, field.ncol)
        cx, cy = field.nrow // 2, field.ncol // 2
        radius = math.ceil(.72 / self.horizontal_scale)
        patch = heights[cx-radius:cx+radius+1, cy-radius:cy+radius+1]
        patch[:] = np.median(patch)
        field.userdata = heights.ravel().tolist()
        output.origin[2] = field.size[2] * heights[cx, cy]
        return output


def stair_segments(level, flights, landing_m, half_length, descending, dimensions=(RISES, TREADS)):
    """出生点为 x=0。按行走顺序生成每个区段的左右边界与顶面绝对高度。"""
    rises, treads = dimensions
    rise, tread = rises[level], treads[level]
    altitude = sum(flights) if descending else 0
    x = APPROACH
    segments = [(-half_length, x, altitude * rise)]
    for i, count in enumerate(flights):
        for _ in range(count):
            altitude += -1 if descending else 1
            segments.append((x, x + tread, altitude * rise))
            x += tread
        if i + 1 < len(flights):
            segments.append((x, x + landing_m, altitude * rise))
            x += landing_m
    if x + .75 > half_length:
        raise ValueError("Stair course exceeds tile length including the exit")
    segments.append((x, half_length, altitude * rise))
    return segments


@dataclass(kw_only=True)
class OpenStairsCfg(BoxFlatTerrainCfg):
    layouts: tuple = ((COUNT,),) * len(RISES)
    landing_m: float = 0.
    descending: bool = False
    dimensions: tuple = (RISES, TREADS)

    def function(self, difficulty, spec, rng):
        output = super().function(difficulty, spec, rng)
        level = round(difficulty * (len(self.dimensions[0]) - 1))
        body = spec.body("terrain")
        cx, cy, _ = output.origin
        segments = stair_segments(level, self.layouts[level], self.landing_m, self.size[0]/2, self.descending, self.dimensions)
        output.origin[2] = segments[0][2]
        for left, right, top in segments:
            if top == 0.:
                continue
            slab = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                                 pos=(cx + (left + right)/2, cy, top - THICKNESS/2),
                                 size=((right - left)/2, HALF_WIDTH, THICKNESS/2))
            output.geometries.append(TerrainGeometry(geom=slab))
        return output


class A2CourseMap(TerrainMap):
    def make_generator(self, cfg):
        layouts = stair_layouts(cfg)
        if len(layouts) != cfg.core_rows:
            raise ValueError("Stair layout count must match terrain rows")
        if any(len(row) not in (1, 2) or any(type(n) is not int or n <= 0 for n in row) for row in layouts):
            raise ValueError("Expected one or two flights with positive integer step counts")
        two_way = any(len(row) == 2 for row in layouts)
        if two_way and cfg.stair_landing_m <= 0.:
            raise ValueError("Two-flight stairs require a positive landing length")
        stairs = dict(layouts=layouts, landing_m=cfg.stair_landing_m, dimensions=stair_dimensions(cfg))
        families = {
            "flat": BoxFlatTerrainCfg(proportion=.2),
            "rough": RoughApproachCfg(proportion=.3, noise_range=(-.09, .09), horizontal_scale=.125,
                                      downsampled_scale=.25, scale_with_difficulty=True, border_width=.25),
            "open_stairs": OpenStairsCfg(proportion=.5, **stairs),
        }
        if two_way:
            families["stairs_down"] = OpenStairsCfg(proportion=.5, descending=True, **stairs)
        return TerrainGeneratorCfg(
            seed=cfg.seed, size=tuple(cfg.patch_size_m), num_rows=cfg.core_rows, num_cols=len(families),
            curriculum=True, border_width=cfg.outer_flat_width_m, border_height=.10, color_scheme="none",
            difficulty_range=(0., 1.), sub_terrains=families)


class A2Surface:
    """雷达查询顶面；世界模型的距离另查询有限厚度的楼梯实体。"""

    def __init__(self, model, device, terrain_map):
        self.map = terrain_map
        self.surface = (PlaneSurface(device) if terrain_map.plane else
                        TerrainSurface.from_model(model, device, terrain_map))
        rises, treads = stair_dimensions(terrain_map.cfg)
        self.rises = torch.tensor(rises, device=device)
        self.treads = torch.tensor(treads, device=device)
        self.slabs = course_segments(terrain_map.cfg, device)
        self.lane_limit = 1.0 if terrain_map.cfg.course_v2 else .92

    def height_unchecked(self, xy):
        return self.surface.height_unchecked(xy)

    def stair_lane_excess(self, xy, origin):
        if self.map.plane:
            return xy[..., 0] * 0 - 2.
        column = (origin[..., 1] / self.map.size[1] + self.map.cols / 2).floor()
        return torch.where(column >= 2, (xy[..., 1] - origin[..., 1]).abs() - self.lane_limit, -2.)

    def route_indices(self, origin):
        length, width = self.map.size
        row = (origin[..., 0] / length + self.map.rows / 2).floor().long().clamp(0, self.map.rows - 1)
        col = (origin[..., 1] / width + self.map.cols / 2).floor().long()
        return col, row

    def route_geometry(self, origin):
        col, row = self.route_indices(origin)
        down = col == 3
        return self.slabs[down.long(), row], col >= 2, down

    def progress_goal(self, origin):
        if self.map.plane:
            return origin[:, 0] * 0 + FLAT_GOAL
        col, row = self.route_indices(origin)
        # 根部需再前行约一个后足到机身的距离，确保四足越线。
        return torch.where(col >= 2, self.slabs[(col == 3).long(), row, -1, 0] + .55, FLAT_GOAL)

    def signed_distance(self, points_w):
        x, y, z = points_w.unbind(-1)
        if self.map.plane:
            return z
        length, width = self.map.size
        row_f = (x / length + self.map.rows / 2).floor()
        row = row_f.long().clamp(0, self.map.rows - 1)
        local_x = x - (row + .5 - self.map.rows / 2) * length
        column = (y / width + self.map.cols / 2).floor()
        local_y = y - (column + .5 - self.map.cols / 2) * width
        left, right, top = self.slabs[(column == 3).long(), row].unbind(-1)
        cx, hx = (left + right)/2, (right - left)/2
        offsets = torch.stack(((local_x[..., None] - cx).abs() - hx,
                               (local_y.abs() - HALF_WIDTH)[..., None].expand_as(cx),
                               (z[..., None] - top + THICKNESS / 2).abs() - THICKNESS / 2), -1)
        slab_sdf = offsets.clamp_min(0).norm(dim=-1) + offsets.amax(-1).clamp_max(0)
        if self.map.cfg.course_v4:
            slab_sdf = slab_sdf.masked_fill(right == left, torch.inf)
        in_stair_tile = (row_f == row) & (column >= 2) & (column < self.map.cols)
        return torch.where(in_stair_tile, torch.minimum(z, slab_sdf.amin(-1)), z - self.surface.height_unchecked(points_w[..., :2]))
