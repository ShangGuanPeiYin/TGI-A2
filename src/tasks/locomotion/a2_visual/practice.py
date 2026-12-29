# Copyright (c) 2026-2027 zh
"""仅持有真实 PD 过阶前的物理快照，不向在线策略提供窗口后续动作。"""

import torch

from agents.supermimic.interfaces import TaskState
from ..a2_stairs.environment import PHYSICS
from ..a2_stairs.route import M, Phase
from ..go2_supermimic.mdp.state_spec import CONTEXT_FRICTION, CONTEXT_ORIGIN
from .course import FLAT

PD_SHARE = .15
PRACTICE_SHARE = .35


class PDStarts:
    """在 CPU 保留快照，设备上只建按专家片段分组的索引。每个非平地片段唯一对应课程和级别。"""

    def __init__(self, env, data):
        task = env.task
        state = TaskState.from_flat(data["initial"], tuple(data["widths"]))
        clip = data["clip"]
        n = len(clip)
        physics = data["physics"]
        self.fields = dict(state=state.data, history=data["histories"])
        shapes = {"history": (task.spec.history_length, task.spec.observation_dim)}
        for name in PHYSICS:
            self.fields[name] = physics[name]
            shapes[name] = tuple(getattr(env.raw.sim.data, name).shape[1:])
        for name, shape in shapes.items():
            src = self.fields[name]
            if src.shape != (n, *shape) or src.dtype != torch.float32 or not torch.isfinite(src).all():
                raise ValueError(f"Invalid PD practice {name}")
        if not torch.equal(data["histories"][:, -1], task.actor_proprioception(state)):
            raise ValueError("PD history does not end at initial state")
        if data["mode"].shape != (n,):
            raise ValueError("Invalid PD practice modes")
        m = task.route(state)
        rows = env.terrain_rows.cpu()[clip]
        layout = task.surface.layouts.cpu()[rows]
        origin = env.origins.cpu()[rows].clone()
        origin[:, 0] += (layout[:, 0]-1).relu()*layout[:, 2]/2
        if (not torch.equal(state.context[:, CONTEXT_ORIGIN], origin)
                or not torch.equal(m[:, M.COUNT:M.TREAD+1], layout)
                or not (state.context[:, CONTEXT_FRICTION] == .6).all()):
            raise ValueError("PD practice terrain or dynamics mismatch")
        # 只取未扰动窗口，排除远处平台、平地和终态。距首末棱各留约一身长的衔接段。
        near = (state.physical[:, 70]-origin[:, 0]).abs() <= m[:, M.EDGE]+.60
        eligible = ((data["mode"] == 0) & (data["course"] != FLAT) & near
                    & (m[:, M.CLOCK] > 0) & (m[:, M.PHASE] != Phase.SUCCESS) & (m[:, M.FAIL] == 0))
        indices = eligible.nonzero().flatten()
        counts = torch.bincount(clip[indices], minlength=len(env.terrain_rows))
        self.counts = counts.to(env.device)
        self.starts = (counts.cumsum(0)-counts).to(env.device)
        self.indices = indices[clip[indices].argsort(stable=True)].to(env.device)

    def select(self, clip, draw):
        # 条件于命中 PD 分支，复用区间内的均匀随机数来选择该片段的某个起点。
        count = self.counts[clip]
        use = (count > 0) & (draw < PD_SHARE)
        offset = (draw[use]/PD_SHARE*count[use]).long().minimum(count[use]-1)
        return use, self.indices[self.starts[clip[use]]+offset].cpu()
