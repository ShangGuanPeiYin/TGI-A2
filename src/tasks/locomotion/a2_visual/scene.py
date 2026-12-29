# Copyright (c) 2026-2027 zh
"""以 MPC 首棱为局部原点，真实碰撞、两路雷达和 TGI 共用薄板几何。"""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.terrains import BoxFlatTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from src.assets.robots.a2.a2_robot import A2_XML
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


def leg_cover_radii(model):
    """在原探针球心放置外包球。最远轴向距离为末端间隙或相邻球心间距的一半。"""
    radii = []
    for i in range(model.ngeom):
        g = model.geom(i)
        if not g.name.endswith("_collision") or "_foot_" in g.name or g.bodyid[0] == 1:
            continue
        if g.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            small, long = g.size[:2]
            if small > long:
                raise ValueError("Expected axial A2 leg cylinder probes")
            cross = small
        elif g.type[0] == mujoco.mjtGeom.mjGEOM_BOX:
            small, middle, long = sorted(g.size)
            cross = np.hypot(small, middle)
        else:
            raise ValueError(f"Unknown leg collision geometry {g.name}")
        radii.extend([np.hypot(cross, max(small, (long-small)/2))] * 3)
    return radii


def swept_overlap(start, end, radius, boxes):
    """球心首尾扫掠外包盒与地面、薄板和顶台相交即保留接触。忽略补齐用空盒。"""
    low = torch.minimum(start, end)-radius[..., None]
    high = torch.maximum(start, end)+radius[..., None]
    center, half = boxes.unbind(-2)
    overlap = (high[:, :, None] >= (center-half)[:, None]) & (low[:, :, None] <= (center+half)[:, None])
    return (overlap.all(-1) & (half[:, None, :, 0] > 0)).any((1, 2))


class StairGeometry(Geometry):
    """按盒体有符号距离选择最近表面，保留独立顶台、板底和板间空隙。"""

    def __init__(self, task):
        super().__init__(task)
        self.terrain_dim += 36
        self.leg_ids = (self.bodies > 0).nonzero().flatten()
        self.cover = self.radii.new_tensor(leg_cover_radii(mujoco.MjModel.from_xml_path(str(A2_XML))))
        if self.cover.shape != self.leg_ids.shape:
            raise ValueError("Leg covers must match TGI probes")
        self.links = self.bodies[self.leg_ids]-1
        self.local_length = self.offsets[self.leg_ids].norm(dim=-1)
        self.link_length = task.kinematics.offsets[1:].norm(dim=-1).reshape(4, 3)

    @torch.no_grad()
    def possible_leg_contact(self, before, after):
        """仅供想象。包住模型线性关节插值、基座最短弧下的整拍路径，额外考虑端点速度。"""
        p, rot, v, w, q, dq = before
        p1, rot1, v1, w1, q1, dq1 = after
        dt = self.task.dt
        both = tuple(torch.cat(pair) for pair in zip(before, after, strict=True))
        a, b = self._frames(both)[-1][:, self.leg_ids].chunk(2)
        row, _ = self.surface.local(p)
        origin = self.surface.origins[row, None, :]
        turn = 2*((rot1-rot).norm(dim=(1, 2))/np.sqrt(8.)).clamp_max(1.).asin()
        turn = torch.maximum(turn, dt*torch.maximum(w.norm(dim=1), w1.norm(dim=1)))
        delta = torch.maximum((q1-q).abs(), dt*torch.maximum(dq.abs(), dq1.abs())).reshape(-1, 4, 3)
        angle = turn[:, None, None] + delta.cumsum(2)
        # 每段旋转向量的二阶导数范数上界为长度乘累计转角平方。
        # 单位时段上相对弦的偏差不超过二阶导上界的 1/8。
        incoming = torch.cat((turn[:, None, None].expand(-1, 4, 1), angle[:, :, :-1]), 2)
        curvature = (incoming.square()*self.link_length).cumsum(2).flatten(1)[:, self.links]
        curvature += angle.flatten(1)[:, self.links].square()*self.local_length
        # 按端点平移速度估计三次 Hermite 插值对直线的最大偏离。
        dp = p1-p
        offset = torch.maximum((dt*v-dp).norm(dim=1), (dt*v1-dp).norm(dim=1))*.25
        pad = self.cover + curvature/8 + offset[:, None] + .001
        return swept_overlap(a-origin, b-origin, pad, self.surface.boxes[row])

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
