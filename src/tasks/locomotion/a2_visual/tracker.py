# Copyright (c) 2026-2027 zh
"""纯运动跟踪器和已验证 PD 目标的监督学习。不读取指令、雷达或特权地形。"""

import torch
from torch import nn
from torch.nn import functional as F

from agents.supermimic.policy import Mlp

from .tracker_windows import AUX_WIDTH, WINDOW
from .tracker_course import STRIDE, event_codes


class MotionTracker(nn.Module):
    """10 个连续本体帧与 10 个稀疏运动帧，经 32 维运动表示输出完整关节动作。"""

    def __init__(self):
        super().__init__()
        hidden = (512, 256, 128)
        self.encoder = Mlp([10*49, *hidden, 32])
        self.decoder = Mlp([10*42+32, *hidden, 12])
        # 固定单位缩放，角速度、关节速度及上拍动作分别为 rad/s、rad/s、动作单位。
        self.register_buffer("body_scale", torch.tensor([1.]*3 + [.25]*3 + [1.]*12 + [.1]*12 + [.25]*12))
        self.register_buffer("motion_scale", torch.tensor([1.]*12 + [.1]*12 + [2.]*3 + [1.]*6 + [2.]*12 + [1.]*4))

    def encode(self, reference):
        if reference.shape[1:] != (10, 49):
            raise ValueError("Expected [N,10,49] motion reference")
        return self.encoder((reference*self.motion_scale).flatten(1)).tanh()

    def features(self, history, latent):
        if history.shape[1:] != (10, 42):
            raise ValueError("Expected [N,10,42] proprioceptive history")
        body = (history*self.body_scale).flatten(1)
        return self.decoder.network[:-1](torch.cat((body, latent), 1))

    def decode(self, history, latent):
        return self.decoder.network[-1](self.features(history, latent))

    def forward(self, history, reference):
        return self.decode(history, self.encode(reference))


class ResponseHead(nn.Module):
    """训练专用。由动作头共享的末层特征预测动作执行后两拍的物理响应。"""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(128, WINDOW*AUX_WIDTH)
        self.register_buffer("scale", torch.tensor([1.]*3 + [.25]*3 + [2.]*12 + [5.]*4))

    def forward(self, features, target, valid):
        predicted = self.head(features).reshape(-1, WINDOW, AUX_WIDTH)
        # 屏蔽末尾缺帧。真实仿真结果是常量，辅助头不会读取未来观测生成动作。
        truth = torch.where(valid[..., None], target.detach(), 0.)
        regression = F.huber_loss(predicted[..., :-4], truth[..., :-4]*self.scale,
                                  reduction="none").mean(-1)
        contact = F.binary_cross_entropy_with_logits(predicted[..., -4:], truth[..., -4:],
                                                     reduction="none").mean(-1)
        count = valid.sum()
        return (regression*valid).sum()/count, (contact*valid).sum()/count, count


def labels(data, split, groups):
    """按原整轨拆分选有效标签，仅将当前阶段所需历史及参考从主机放入训练设备。"""
    mask = torch.zeros_like(data.valid)
    for course, level in groups:
        mask |= (data.course == course) & (data.level == level)
    rows = (mask & data.valid & (data.split == split)).nonzero().flatten()
    if not len(rows):
        raise ValueError(f"No verified labels for split {split}, groups {groups}")
    fields = (data.history, data.reference, data.action, data.aux, data.aux_valid)
    tensors = tuple(x[rows.to(x.device)].to(rows.device) for x in fields)
    if not tensors[-1][:, 0].all():
        raise ValueError("A verified action requires a measured response")
    return (*tensors, event_codes(data)[rows])


def _cycled(rows, count, rng):
    return torch.cat([rows[torch.randperm(len(rows), generator=rng)]
                      for _ in range((count+len(rows)-1)//len(rows))])[:count]


def mixed_order(strata, nominal, seed, *, clone_only=False):
    """保留全部名义示范。按任务与事件分配纠偏，空桶不借额，任一标签每轮至多四次。"""
    rng = torch.Generator().manual_seed(seed)
    if clone_only:
        return torch.randperm(nominal, generator=rng), 0
    original, corrections = strata[:nominal], strata[nominal:]
    groups = (original//STRIDE).unique()
    largest = int(torch.bincount(original//STRIDE).max())
    buckets = [original[original//STRIDE == c].unique().tolist() for c in groups]
    kept, quota = [], {}
    for events in buckets:
        for key in events:
            rows = (original == key).nonzero().flatten()
            count = min(4*len(rows), max(len(rows), largest//len(events)))
            kept.append(_cycled(rows, count, rng))
            quota[key] = len(groups)*len(events)
    all_rows = torch.cat(kept)
    order = all_rows[torch.randperm(len(all_rows), generator=rng)]
    added = []
    for key, divisor in quota.items():
        rows = (corrections == key).nonzero().flatten()
        count = min(len(order)//(3*divisor), 4*len(rows))
        if count:
            added.append(_cycled(rows, count, rng))
    if not added:
        return order, 0
    extra = torch.cat(added)
    count, size = len(extra), len(order)+len(extra)
    mixed = torch.empty(size, dtype=torch.long)
    slots = torch.zeros(size, dtype=torch.bool)
    slots[(2*torch.arange(count)+1)*size//(2*count)] = True
    mixed[~slots] = order
    mixed[slots] = extra[torch.randperm(count, generator=rng)]+nominal
    return mixed, count


def imitation_step(policy, auxiliary, optimizer, batch, corrected):
    history, reference, target, response, valid = batch
    optimizer.zero_grad(set_to_none=True)
    features = policy.features(history, policy.encode(reference))
    predicted = policy.decoder.network[-1](features)
    per_row = F.huber_loss(predicted, target.detach(), reduction="none").mean(1)
    action = per_row.mean()
    motion, contact, count = auxiliary(features, response, valid)
    objective = action + .05*motion + .005*contact
    objective.backward()
    norm = nn.utils.clip_grad_norm_((*policy.parameters(), *auxiliary.parameters()),
                                    max_norm=1., error_if_nonfinite=True)
    optimizer.step()
    return torch.stack((action, norm, (per_row*~corrected).sum(), (per_row*corrected).sum(),
                        motion*count, contact*count, count, objective)).detach()


@torch.no_grad()
def measure(policy, batch, batch_size):
    """全量留出集，按关节和样本数加权，角度误差以 rad 报告。"""
    history, reference, target = batch[:3]
    predicted = torch.cat([policy(h, r) for h, r in zip(history.split(batch_size),
                                                        reference.split(batch_size), strict=True)])
    error = (predicted-target)*.25
    return dict(labels=len(target), huber=F.huber_loss(predicted, target).item(),
                mae_rad=error.abs().mean().item(), rmse_rad=error.square().mean().sqrt().item(),
                max_rad=error.abs().max().item())
