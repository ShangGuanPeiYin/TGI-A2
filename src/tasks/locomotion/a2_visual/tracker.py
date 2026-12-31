# Copyright (c) 2026-2027 zh
"""纯运动跟踪器和已验证 PD 目标的监督学习。不读取指令、雷达或特权地形。"""

import torch
from torch import nn
from torch.nn import functional as F

from agents.supermimic.policy import Mlp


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

    def decode(self, history, latent):
        if history.shape[1:] != (10, 42):
            raise ValueError("Expected [N,10,42] proprioceptive history")
        body = (history*self.body_scale).flatten(1)
        return self.decoder(torch.cat((body, latent), 1))

    def forward(self, history, reference):
        return self.decode(history, self.encode(reference))


def labels(data, split, groups):
    """先筛选课程和有效性，再取张量；无效帧即使含未知动作也不得参与损失。"""
    mask = torch.zeros_like(data.valid)
    for course, level in groups:
        mask |= (data.course == course) & (data.level == level)
    rows = (mask & data.valid & (data.split == split)).nonzero().flatten()
    if not len(rows):
        raise ValueError(f"No verified labels for split {split}, groups {groups}")
    return tuple(x[rows] for x in (data.history, data.reference, data.action))


def mixed_order(nominal, verified, seed):
    """每轮完整遍历名义集。纠偏随机排列至多四次，均匀穿插且不改变初始 BC 的洗牌。"""
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(nominal, generator=rng)
    count = min(nominal//3, 4*verified)
    if not count:
        return order, 0
    cycles = (count+verified-1)//verified
    added = torch.cat([torch.randperm(verified, generator=rng) for _ in range(cycles)])[:count]
    size = nominal+count
    mixed = torch.empty(size, dtype=torch.long)
    slots = torch.zeros(size, dtype=torch.bool)
    slots[(2*torch.arange(count)+1)*size//(2*count)] = True
    mixed[~slots], mixed[slots] = order, added+nominal
    return mixed, count


def imitation_step(policy, optimizer, batch, *, corrected=None):
    history, reference, target = batch
    optimizer.zero_grad(set_to_none=True)
    predicted = policy(history, reference)
    loss = F.huber_loss(predicted, target, delta=1.)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1., error_if_nonfinite=True)
    optimizer.step()
    terms = [loss.detach(), norm]
    if corrected is not None:
        per_row = F.huber_loss(predicted.detach(), target, reduction="none").mean(1)
        terms.extend(((per_row*~corrected).sum(), (per_row*corrected).sum()))
    return torch.stack(terms)


@torch.no_grad()
def measure(policy, batch, batch_size):
    """全量留出集，按关节和样本数加权，角度误差以 rad 报告。"""
    history, reference, target = batch
    predicted = torch.cat([policy(h, r) for h, r in zip(history.split(batch_size),
                                                        reference.split(batch_size), strict=True)])
    error = (predicted-target)*.25
    return dict(labels=len(target), huber=F.huber_loss(predicted, target).item(),
                mae_rad=error.abs().mean().item(), rmse_rad=error.square().mean().sqrt().item(),
                max_rad=error.abs().max().item())
