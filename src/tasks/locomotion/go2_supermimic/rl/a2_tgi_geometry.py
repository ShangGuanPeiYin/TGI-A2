# Copyright (c) 2026-2027 zh
"""A2 世界坐标状态、碰撞球、接触雅可比与地形特征。

改编自 ETH Zurich TGI 7dc5dbe 的 tgi_anymal/mdp/{kinematics,terrain,field}.py，
许可见 agents/supermimic/LICENSE_TGI。A2 的足端 site 位于球心，镂空板不能向下延拓。
"""

import mujoco
import numpy as np
import torch

from src.assets.robots.a2.a2_robot import A2_XML
from ..mdp.a2_course import HALF_WIDTH, THICKNESS
from ..mdp.reference_rotations import axis_angle_to_mat, mv3, yaw_mat
from ..mdp.reference_state import JOINT_VELOCITY
from ..mdp.state_spec import CONTEXT_DYNAMICS, CONTEXT_ENCODER_BIAS, FOOT_NAMES, JOINT_NAMES


def _spheres(model):
    """A2 圆柱及长箱体沿长轴布球，机身宽箱体沿面布球，半径取最短半轴。"""
    offsets, radii, bodies, groups = [], [], [], []
    for index in range(model.ngeom):
        geom = model.geom(index)
        if not geom.name.endswith("_collision") or "_foot_" in geom.name:
            continue
        body = int(geom.bodyid[0])
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, geom.quat)
        size = geom.size
        if geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            size = size[[0, 0, 1]]
        elif geom.type[0] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError(f"Unsupported A2 collider {geom.name}")
        radius = size.min()
        extent = size - radius
        if body == 1:
            points = np.array([[x, y, 0] for x in (-1, 1) for y in (-1, 1)]) * extent
            group = 8
        else:
            axis = int(extent.argmax())
            points = np.array([[-1., 0., 1.]]).T * np.eye(3)[axis] * extent
            group = FOOT_NAMES.index(geom.name[:2]) + (4 if "_thigh" in geom.name else 0)
        offsets.extend(geom.pos + points @ rot.reshape(3, 3).T)
        radii.extend([radius] * len(points))
        bodies.extend([body - 1] * len(points))
        groups.extend([group] * len(points))
    return np.stack(offsets), radii, bodies, groups


def _grid(x, y, device):
    return torch.stack(torch.meshgrid(torch.linspace(*x, device=device),
                                      torch.linspace(*y, device=device), indexing="ij"), -1).flatten(0, 1)


class Geometry:
    """所有关节、接触体按 FL、FR、RL、RR 排列，接触体分足、小腿、大腿、机身。"""

    first_stair_column = 2

    def __init__(self, task):
        self.task = task
        self.surface = task.surface
        device = task.device
        model = mujoco.MjModel.from_xml_path(str(A2_XML))
        if [model.joint(name).id for name in JOINT_NAMES] != list(range(1, 13)):
            raise ValueError("Unexpected A2 joint order")
        points, radii, bodies, groups = _spheres(model)
        self.offsets = torch.tensor(points, dtype=torch.float32, device=device)
        self.radii = torch.tensor(radii, dtype=torch.float32, device=device)
        self.bodies = torch.tensor(bodies, device=device)
        base = torch.tensor([i for i, body in enumerate(bodies) if body == 0], device=device)
        self.base_offsets, self.base_radii = self.offsets[base], self.radii[base]
        self.other = torch.tensor(groups, device=device)[None] != torch.arange(9, device=device)[:, None]
        self.foot_radius = float(model.geom("FL_foot_collision").size[0])
        self.base_grid = _grid((-.7, .9, 9), (-.45, .45, 5), device)
        self.foot_grid = _grid((-.03, .03, 3), (-.03, .03, 3), device)
        self.terrain_dim = 1 + len(self.base_grid) + 4 * (1 + len(self.foot_grid)) + 4 * len(points)
        # 足与小腿属于同一刚体，力的作用点不同。大腿不受膝关节驱动。
        legs = torch.eye(4, device=device).repeat_interleave(3, dim=1)
        thigh = legs.clone()
        thigh[:, 2::3] = 0.
        self.mask = torch.cat((legs, legs, thigh, legs.new_zeros(1, 12)))

        def controls(values):
            return task.default_joint_pos.new_tensor([values[name.split("_")[1]] for name in JOINT_NAMES])

        control = task.cfg.control
        self.kp, self.kd = controls(control.stiffness), controls(control.damping)
        self.scale, self.limit = controls(control.action_scales), controls(control.effort_limit)

    def base_clearance(self, S):
        xyz = S[0][:, None] + mv3(S[1][:, None], self.base_offsets)
        distance, n = self._field(xyz)
        clearance = distance - self.base_radii + ((xyz - xyz.detach()) * n).sum(-1)
        return clearance.gather(1, clearance.detach().argmin(1, True)).squeeze(1)

    def state(self, state):
        return self.task.generalized_state(state)

    def physical(self, state, action, S1, F, p_load, *, leg_peak=None):
        """构造 125 维任务物理视图及四元数、世界高度。动力学上下文含实际增益偏差。"""
        q, qd = S1[-2:]
        dynamics = state.context[:, CONTEXT_DYNAMICS]
        target = self.task.default_joint_pos + self.scale * action - state.context[:, CONTEXT_ENCODER_BIAS]
        torque = self.kp * (1 + dynamics[:, 13:25]) * (target - q) - self.kd * (1 + dynamics[:, 25:37]) * qd
        acceleration = (qd - state.physical[:, JOINT_VELOCITY]) / self.task.dt
        # A2 传感器记录的是机器人对地面的力。TGI 的真实和想象 Critic 输入统一屏蔽角动量。
        if leg_peak is None:
            leg_peak = F[:, 4:12].norm(dim=-1).amax(-1, keepdim=True)
        auxiliary = torch.cat((acceleration, p_load[:, :4], -F[:, :4].flatten(1),
                               torque.clamp(-self.limit, self.limit), leg_peak,
                               q.new_zeros(len(q), 3)), -1)
        return self.task.physical_state(S1, auxiliary)

    def _frames(self, S, *, feet_only=False):
        """按 A2 髋、股、膝的三层结构并行计算关节世界轴、原点和球心。"""
        p, R, _, _, q, _ = S
        kin = self.task.kinematics
        local = axis_angle_to_mat(kin.axes[1:], q).unflatten(1, (4, 3))
        offsets = kin.offsets[1:].view(4, 3, 3)
        pos, rot = p[:, None], R[:, None]
        origins, rotations, axes = [], [], []
        for i in range(3):
            pos = pos + mv3(rot, offsets[:, i])
            if not feet_only:
                axes.append(mv3(rot, kin.axes[1:].view(4, 3, 3)[:, i]))
            rot = rot @ local[:, :, i]
            origins.append(pos)
            rotations.append(rot)
        feet = pos + mv3(rot, kin.site_offsets)
        if feet_only:
            return feet
        ax = torch.stack(axes, 2).flatten(1, 2)
        org = torch.stack(origins, 2).flatten(1, 2)
        positions = torch.cat((p[:, None], org), 1)
        matrices = torch.cat((R[:, None], torch.stack(rotations, 2).flatten(1, 2)), 1)
        centers = positions[:, self.bodies] + mv3(matrices[:, self.bodies], self.offsets)
        return ax, org, feet, centers

    @torch.no_grad()
    def _field(self, points):
        """逐点选择最近实体，保留板底、板边、基础地面与板间空隙，返回距离和外法向。"""
        x, y, z = points.unbind(-1)
        up = torch.zeros_like(points)
        up[..., 2] = 1.
        terrain = self.surface.map
        if terrain.plane:
            return z - self.task.surface_height(points[..., :2]), up
        length, width = terrain.size
        row = (x / length + terrain.rows / 2).floor()
        col = (y / width + terrain.cols / 2).floor()
        stairs = (col >= self.first_stair_column) & (col < terrain.cols) & (row >= 0) & (row < terrain.rows)
        lx = x - (row + .5 - terrain.rows / 2) * length
        ly = y - (col + .5 - terrain.cols / 2) * width
        left, right, top = self.surface.slabs[(col == 3).long(), row.long().clamp(0, terrain.rows-1)].unbind(-1)
        # 各踏板半宽相同，比较 xz 平面点到矩形的距离即可，不把填充行当踏板。
        dx = torch.maximum(left - lx[..., None], lx[..., None] - right).relu()
        dz = ((z[..., None] - top + THICKNESS/2).abs() - THICKNESS/2).relu()
        best = (dx.square() + dz.square()).masked_fill((left == right) | (top == 0), torch.inf).argmin(-1, True)
        l, r, t = (value.gather(-1, best).squeeze(-1) for value in (left, right, top))
        delta = torch.stack((lx - (l+r)/2, ly, z - t + THICKNESS/2), -1)
        gap = delta.abs() - torch.stack(((r-l)/2, torch.full_like(y, HALF_WIDTH), torch.full_like(z, THICKNESS/2)), -1)
        outside = gap.relu()
        distance = outside.norm(dim=-1) + gap.amax(-1).clamp_max(0)
        # 实体内部选择最近面，表面恰好零距离时法向也不能退化。
        axis = torch.zeros_like(delta).scatter_(-1, gap.argmax(-1, True), 1.)
        normal = torch.where((distance <= 0)[..., None], axis, torch.nn.functional.normalize(outside, dim=-1))
        normal = normal * torch.where(delta < 0, -1., 1.)
        normal = torch.where((z < distance)[..., None], up, normal)
        distance = torch.minimum(z, distance)
        # 粗糙地形采用原栅格双线性曲面的局部切平面，避免把粗糙地近似成竖直方柱。
        h, u, v = self._height_cell(points[..., :2])
        h00, h01, h10, h11 = h
        gx = (1-v)*(h01-h00) + v*(h11-h10)
        gy = (1-u)*(h10-h00) + u*(h11-h01)
        hxy = (1-v)*h00 + v*h10 + u*gx
        rough_n = torch.nn.functional.normalize(torch.stack((-gx, -gy, torch.full_like(z, self.surface.surface.res)), -1), dim=-1)
        return (torch.where(stairs, distance, (z - hxy)*rough_n[..., 2]),
                torch.where(stairs[..., None], normal, rough_n))

    def _height_cell(self, xy):
        grid = self.surface.surface
        h = grid.h
        x = ((xy[..., 0] - grid.origin[0])/grid.res).clamp(0, h.shape[1]-1.001)
        y = ((xy[..., 1] - grid.origin[1])/grid.res).clamp(0, h.shape[0]-1.001)
        i, j = x.long(), y.long()
        return (h[j, i], h[j, i+1], h[j+1, i], h[j+1, i+1]), x-i, y-j

    def _contacts(self, feet, centers, ax, org):
        xyz = torch.cat((feet, centers), 1)
        distance, n = self._field(xyz.detach())
        # 距离场的一阶导数为所选表面的法向，避免把所有候选板留在 32 步反传图。
        distance = (distance + ((xyz - xyz.detach()) * n).sum(-1)).clamp(max=.6)
        clearance = distance[:, 4:] - self.radii
        idx = clearance.detach()[:, None].masked_fill(self.other, torch.inf).argmin(-1)
        gi = idx.unsqueeze(-1).expand(-1, -1, 3)
        normal = torch.cat((n[:, :4], n[:, 4:].gather(1, gi)), 1)
        x = torch.cat((feet - self.foot_radius * normal[:, :4],
                       centers.gather(1, gi) - self.radii[idx, None] * normal[:, 4:]), 1)
        phi = torch.cat((distance[:, :4] - self.foot_radius, clearance.gather(1, idx)), 1)
        return {"phi": phi, "n": normal, "x": x, "ax": ax, "org": org}, clearance, n[:, 4:]

    @torch.no_grad()
    def _unsupported(self, foot_pts):
        if self.surface.map.plane:
            nearest = self.task.surface_height(foot_pts)
        else:
            grid = self.surface.surface
            i = ((foot_pts[..., 0] - grid.origin[0])/grid.res).round().long().clamp(0, grid.h.shape[1]-1)
            j = ((foot_pts[..., 1] - grid.origin[1])/grid.res).round().long().clamp(0, grid.h.shape[0]-1)
            nearest = grid.h[j, i]
        return torch.sigmoid(((nearest - nearest[..., 4:5]).abs() - .03) / .01).mean(-1)

    @torch.no_grad()
    def unsupported(self, S):
        """仅查询下一拍悬空率，截断判定无需重新计算接触几何。"""
        feet = self._frames(S, feet_only=True)
        H2 = yaw_mat(S[1])[:, :2, :2]
        return self._unsupported(feet[..., None, :2] + mv3(H2[:, None], self.foot_grid)[:, None])

    def context(self, state, S):
        """几何、足迹和高度均在预测的 S 上重新查询，不读取回放帧位姿。"""
        p, R = S[:2]
        ax, org, feet, centers = self._frames(S)
        geo, clearance, normals = self._contacts(feet, centers, ax, org)
        H = yaw_mat(R)
        H2 = H[:, :2, :2]
        base_pts = p[:, None, :2] + mv3(H2[:, None], self.base_grid)
        foot_pts = feet[..., None, :2] + mv3(H2[:, None], self.foot_grid)[:, None]
        h0 = self.task.surface_height(p[:, :2])[:, None]
        hb = (p[:, 2:] - h0).clamp(-1., 2.)
        base = (self.task.surface_height(base_pts) - h0).clamp(-1., 1.)
        h = self.task.surface_height(foot_pts)
        clear = feet[..., 2] - self.foot_radius - h[..., 4]
        rel = (h - h[..., 4:5]).clamp(-1., 1.)
        dist = clearance.clamp(-.1, .3)
        nrm = mv3(H.transpose(-1, -2)[:, None], normals) * (dist.detach() < .3).unsqueeze(-1)
        tf = torch.cat((hb, base, clear.clamp(-.5, 1.), rel.flatten(1), dist, nrm.flatten(1)), -1)
        return {"tf": tf, "geo": geo, "unsup": self._unsupported(foot_pts)}
