# Copyright (c) 2026-2027 zh
"""A2 V2 想象复用最近的真实雷达快照，旧课程按扫描相位分组。"""

from agents.supermimic.learner import Learner
from agents.supermimic.imagine import Imagination


class A2Imagination(Imagination):
    def _reward(self, state, action, predicted, failure, history):
        decision = history if self.task.cfg.terrain.tgi else history[:, -1]
        terms = self.task.reward_terms(state, action, predicted, failure, decision)
        return self.task.dt * sum(getattr(self.task.cfg.reward.scales, name) * value for name, value in terms.items())



class A2ScanLearner(Learner):
    imagination_type = A2Imagination

    def __init__(self, task, *args, **kwargs):
        if task.cfg.terrain.tgi:
            from .a2_tgi_imagination import TGIImagination
            self.imagination_type = TGIImagination
        super().__init__(task, *args, **kwargs)

    def _imagination_batches(self, seed):
        if self.task.cfg.terrain.course_v2:
            yield from super()._imagination_batches(seed)
            return
        horizons = self.task.steps_to_scan(seed.state).clamp_max(self.config.horizon)
        # 相同剩余扫描步数一起展开，每个种子均参与更新且只计一次。
        sizes = horizons.bincount(minlength=self.config.horizon + 1).tolist()
        order = horizons.argsort()
        start = 0
        for horizon, count in enumerate(sizes):
            if count == 0:
                continue
            for indices in order[start:start + count].split(self.execution.imag_microbatch):
                yield seed.index(indices), horizon
            start += count
