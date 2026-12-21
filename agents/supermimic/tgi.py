# Copyright (c) 2026 ETH Zurich
"""取自 TGI 7dc5dbe 的三维冲量网络与旋转算子，许可见 LICENSE_TGI。

保留上游的局部增量、接触门、摩擦锥和雅可比运算。上下文宽度由机器人指定，
统计提交与现有采集事务合并。
"""
import torch
import torch.nn as nn

from .world_model import RunningNorm

NUM_J, NUM_FEET, INV_DIM = 12, 4, 36


class IncrementNorm(RunningNorm):
    def __init__(self, width, eps=.01):
        super().__init__(width)
        self.count.zero_()
        self.eps = eps

    def std(self):
        return torch.sqrt(self.var + self.eps ** 2)

    def forward(self, x):
        return (x - self.mean) / self.std()


def skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(v.shape[:-1] + (3, 3))


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    th2 = (v * v).sum(-1, keepdim=True).unsqueeze(-1)
    th = torch.sqrt(th2 + 1e-12)
    small = th2 < 1e-8
    a = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-12))
    K = skew(v)
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K)
    return eye + a * K + b * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos = ((tr - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    th = torch.acos(cos)
    vee = torch.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    s = torch.where(th < 1e-4, 0.5 + th * th / 12, th / (2 * torch.sin(th)))
    return s.unsqueeze(-1) * vee


def yaw_mat(R: torch.Tensor) -> torch.Tensor:
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    o, i = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, i), -1).reshape(R.shape[:-2] + (3, 3))


def mat_to_6d(R: torch.Tensor) -> torch.Tensor:
    return R[..., :, :2].flatten(-2)

def invariant_features(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (mat_to_6d(H.transpose(-1, -2) @ R), (Rt @ v.unsqueeze(-1)).squeeze(-1), (Rt @ w.unsqueeze(-1)).squeeze(-1),
         q, qd), -1)


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


DYN_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J


class WorldModel(nn.Module):

    def __init__(self, terrain_dim: int, context_dim: int):
        super().__init__()
        self.in_dim = INV_DIM + terrain_dim + 2 * NUM_J + context_dim
        self.in_norm = IncrementNorm(self.in_dim)
        self.out_norm = IncrementNorm(DYN_OUT, eps=1e-4)

    def inputs(self, S, tf, a, a_prev, xi_n):
        return torch.cat((invariant_features(S), tf, a, a_prev, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            ((H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ R1),
             (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1), (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1), q1 - q, qd1 - qd), -1)

    @staticmethod
    def state_error(S_hat, S):
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            ((H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ Rh),
             (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1), (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1), qh - q, qdh - qd), -1)


class ImpulseWorldModel(WorldModel):

    GATE_EPS, GATE_TAU = 0.04, 0.01
    F0, MU = 100.0, 1.0
    Q_SCALE = (500.0, 100.0, 50.0)

    def __init__(self, terrain_dim: int, context_dim: int, hidden, joint_mask: torch.Tensor, *, auxiliary=0):
        super().__init__(terrain_dim, context_dim)
        self.nb = joint_mask.shape[0]
        self.nq = 6 + joint_mask.shape[1]
        n_out = DYN_OUT + 4 * self.nb + DYN_OUT * self.nq
        self.motion_width = n_out
        self.net = mlp(self.in_dim, list(hidden), n_out + auxiliary, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("jmask", joint_mask.float())

    @staticmethod
    def _force(H, n, lam, tangent, mu):
        # 把水平基旋转到切平面。竖直端面也保留两个独立摩擦自由度。
        # 选择更近的正／负 z 极，避免底面出现 1+n_z 近零。
        t = (H.unsqueeze(-3) @ nn.functional.pad(tangent, (0, 1)).unsqueeze(-1)).squeeze(-1)
        nz = n[..., 2:]
        pole = torch.where(nz >= 0., 1., -1.)
        bisector = torch.cat((n[..., :2], nz + pole), -1)
        tangent = t - bisector * ((t * n).sum(-1, keepdim=True) / (1 + nz.abs()))
        length = torch.sqrt(tangent.square().sum(-1, keepdim=True) + 1e-8)
        return lam.unsqueeze(-1) * (n + mu * torch.tanh(length) * tangent / length)

    def step_full(self, S, tf, a, a_prev, xi_n, geo):
        S1, logits, F, p_load, _, _ = self._impulse_step(S, tf, a, a_prev, xi_n, geo)
        return S1, logits, F, p_load

    def _impulse_step(self, S, tf, a, a_prev, xi_n, geo):
        p, R, v, w, q, qd = S
        y = self.net(self.in_norm(self.inputs(S, tf, a, a_prev, xi_n)))
        y_free = y[..., :DYN_OUT]
        yc = y[..., DYN_OUT : DYN_OUT + 4 * self.nb].unflatten(-1, (self.nb, 4))
        Bm = y[..., DYN_OUT + 4 * self.nb : self.motion_width].unflatten(-1, (DYN_OUT, self.nq))
        H = yaw_mat(R)
        phi, n, x = geo["phi"], geo["n"], geo["x"]
        gate = torch.sigmoid((self.GATE_EPS - phi) / self.GATE_TAU)
        p_load = gate * torch.sigmoid(yc[..., 0])
        lam = p_load * nn.functional.softplus(yc[..., 1]) * self.F0
        F = self._force(H, n, lam, yc[..., 2:4], geo.get("mu", self.MU))
        # 广义力依次为基座系合力、力矩和关节扭矩。
        f_w = F.sum(-2)
        m_w = torch.cross(x - p.unsqueeze(-2), F, dim=-1).sum(-2)
        lever = x.unsqueeze(-2) - geo["org"].unsqueeze(-3)  # (..., nb, nj, 3)
        tau_b = (geo["ax"].unsqueeze(-3) * torch.cross(lever, F.unsqueeze(-2).expand_as(lever), dim=-1)).sum(-1)
        tau = (tau_b * self.jmask).sum(-2)
        Rt = R.transpose(-1, -2)
        fs, ms, ts = self.Q_SCALE
        Q = torch.cat(((Rt @ f_w.unsqueeze(-1)).squeeze(-1) / fs, (Rt @ m_w.unsqueeze(-1)).squeeze(-1) / ms, tau / ts), -1)
        y_dyn = y_free + (Bm @ Q.unsqueeze(-1)).squeeze(-1)
        d = y_dyn * self.out_norm.std() + self.out_norm.mean
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        pf = p_load[..., :NUM_FEET].clamp(1e-5, 1 - 1e-5)
        return (p1, R1, v1, w1, q + dq, qd + dqd), torch.log(pf) - torch.log1p(-pf), F, p_load, yc, y[..., self.motion_width:]


class SuccessWindow:
    """移植 env/sgs.py 的分组滑窗和权重，组间配额与开放行由 A2 决定。"""

    def __init__(self, paths, rows, device):
        groups = len(paths)
        self.rows = rows
        self.outcomes = torch.zeros(groups * rows, 16, device=device)
        # 各行沿课程前序传播，不能按物理行号排序。预计算所有前序的衰减矩阵。
        decay = torch.eye(rows).repeat(groups, 1, 1)
        for group, path in enumerate(paths):
            for prev, curr in zip(path, path[1:]):
                decay[group, curr] = torch.maximum(decay[group, curr], .25 * decay[group, prev])
        self.decay = decay.to(device)
        self.count = torch.zeros(groups * rows, device=device, dtype=torch.long)

    def record(self, cfg_ids, success):
        ids, order = torch.sort(cfg_ids, stable=True)
        pos = torch.arange(len(ids), device=ids.device)
        first = torch.full_like(self.count, len(ids)).scatter_reduce(0, ids, pos, "amin")
        slot = (self.count[ids] + pos - first[ids]) % 16
        # 同一行单次超过窗口容量时只写最后 16 条，避免并发覆盖。
        sizes = torch.zeros_like(self.count).index_add_(0, ids, torch.ones_like(ids))
        keep = pos - first[ids] >= sizes[ids] - 16
        self.outcomes[ids[keep], slot[keep]] = success[order[keep]].float()
        self.count += sizes

    def distribution(self, prior_cdf, *, explore=None):
        """保留一半课程先验。指定目标行时，另留四分之一探索，防止未见或全败行饥饿。"""
        p = self.outcomes.sum(-1) / self.count.clamp(1, 16)
        p = (self.decay * p.view(-1, 1, self.rows)).amax(-1)
        w = (p + 1e-8) ** (5 * .8) * (1 - p + 1e-8) ** (5 * .2)
        logits = torch.log(w.clamp_min(1e-8) + 1e-8).view(-1, self.rows) / 2
        allowed = torch.diff(prior_cdf, prepend=torch.zeros_like(prior_cdf[:, :1])) > 0
        if explore is not None:
            allowed = allowed | explore
        guided = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
        if explore is not None:
            guided = .5 * (guided + explore / explore.sum())
        # 旧 CDF 到 1 后仍可能有探索行。对合成分布归一化，保持末尾零质量行严格不可选。
        cdf = .5 * (guided.cumsum(-1) + prior_cdf)
        return cdf / cdf[:, -1:]
