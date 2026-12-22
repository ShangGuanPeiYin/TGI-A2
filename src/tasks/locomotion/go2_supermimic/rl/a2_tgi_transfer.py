# Copyright (c) 2026-2027 zh
"""A2 TGI 的第二级换步起点与停滞价值输入迁移。"""

import torch
from torch import nn
from torch.nn import functional as F


class StallInput(nn.Module):
    """保持旧矩阵乘法形状，避免补零列仍因 GEMM 分块改变旧值。"""

    def __init__(self, linear):
        super().__init__()
        self.weight, self.bias = linear.weight, linear.bias
        with torch.no_grad():
            self.weight[:, -2:].zero_()

    def forward(self, x):
        original = F.linear(x[..., :-2].contiguous(), self.weight[:, :-2].contiguous(), self.bias)
        return original + F.linear(x[..., -2:], self.weight[:, -2:])


def migrate_stall_input(data, width):
    """保留原始特征统计、Adam 步数和已有列的动量。"""
    critic = data["critic"]
    key = "net.network.0.weight"
    weight = critic[key]
    if weight.shape[1] == width:
        return
    if weight.shape[1] != width - 2 or data["spec"]["privileged_dim"] != width - 2:
        raise ValueError("Unexpected critic input width for stall migration")
    optimizer = data["learner"]["critic"]
    first = optimizer["param_groups"][0]["params"][0]
    for name, moment in optimizer["state"].get(first, {}).items():
        if name != "step":
            if moment.shape != weight.shape:
                raise ValueError(f"Unexpected critic moment shape: {name}")
            optimizer["state"][first][name] = F.pad(moment, (0, 2))
    critic[key] = F.pad(weight, (0, 2))
    critic["normalizer.mean"] = F.pad(critic["normalizer.mean"], (0, 2))
    critic["normalizer.var"] = F.pad(critic["normalizer.var"], (0, 2), value=1.)
    data["spec"]["privileged_dim"] = width


class StepTwoSeeds:
    """与回放同槽记录起点，不跨 reset 或 FPM 发布边界。"""

    def __init__(self, replay):
        self.replay = replay
        self.age = torch.zeros(replay.num_envs, dtype=torch.long, device=replay.device)
        self.planted = torch.zeros_like(self.age)
        self.tags = torch.zeros_like(replay.done, dtype=torch.int16)

    def record(self, course, first, done, all_loaded):
        # 记录动作前已在第一级的轨迹。正值区分普通上行和 20 cm，负值为成功前缀长度。
        up = course.family_ids == 2
        rise = course.rises[course.levels]
        self.age = torch.where(first & ~done, self.age + 1, 0)
        valid = (self.age > 0) & up & course.route_valid
        # 四足连续承重 0.1 s 后不再取该次首级的难例。成功对照可晚于一个想象窗口。
        self.planted = torch.where(valid & (all_loaded | (self.planted >= 5)), self.planted + 1, 0)
        early = valid & (self.age <= 32) & (self.planted < 5)
        success = valid & (rise >= .16) & (rise <= .19) & (course.route_segment == 3)
        tag = torch.where(success, -self.age, up.long() + (early & (rise == .20)).long())
        self.tags[self.replay.clock % self.replay.capacity] = tag

    def __call__(self, rows, absolute):
        # 只在均匀样本里的上行位置替换，约三分之二取难例，其余取有效换步对照。
        r = self.replay
        up = (self.tags[absolute % r.capacity, rows] != 0).nonzero().flatten()
        quota = len(up) // 8
        if not quota:
            return rows, absolute
        times = torch.arange(r.clock - r.policy_size, r.clock, device=rows.device)
        tags = self.tags[times % r.capacity]
        for mask, dst in ((tags == 2, up[:quota - quota // 3]), (tags < 0, up[quota - quota // 3:quota])):
            # 同一环境最多取一个起点。缺少候选时原样保留均匀采样。
            candidates = mask.any(0).nonzero().flatten()
            chosen = candidates[torch.randperm(len(candidates), device=rows.device)[:len(dst)]]
            if not len(chosen):
                continue
            score = torch.rand(len(times), len(chosen), device=rows.device)
            index = score.masked_fill(~mask[:, chosen], -1.).argmax(0)
            # 已确认第二级的对照，从确认前最多 16 拍中抽样，包括换步动作本身。
            span = (-tags[index, chosen].long()).clamp(1, 16).minimum(index + 1)
            back = (torch.rand(len(chosen), device=rows.device) * span).long()
            rows[dst[:len(chosen)]] = chosen
            absolute[dst[:len(chosen)]] = times[index - back]
        return rows, absolute
