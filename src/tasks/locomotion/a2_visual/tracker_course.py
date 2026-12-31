# Copyright (c) 2026-2027 zh
"""运动跟踪器自然起点评估、独立课程升降和自主访问状态的采样与重标。"""

import torch

from .course import DOWN, FLAT, LEVELS, ROUND, UP


def eligible_groups(data):
    """每个几何都需要独立的训练、验证和测试示范，按完整轨迹隔离。"""
    if data.valid.dtype != torch.bool or not ((data.split >= 0) & (data.split <= 2)).all():
        raise ValueError("Invalid label validity or split")
    if len(torch.stack((data.clip, data.split), 1).unique(dim=0)) != data.clip.unique().numel():
        raise ValueError("A demonstration crossed a split boundary")
    groups = torch.stack((data.course, data.level), 1)
    pools = [set(map(tuple, groups[data.valid & (data.split == s)].unique(dim=0).tolist())) for s in range(3)]
    eligible = set.intersection(*pools)
    if (FLAT, 0) not in eligible:
        raise ValueError("Independent train, validation and test flat routes required")
    return eligible


def threshold(course, level):
    if course == FLAT:
        return .98
    if course == ROUND:
        return .80
    return .95 if level <= 3 else .90 if level <= 7 else .85


class TrackerCourse:
    """保留平地回练，两条独立单向课的已掌握难度限制往返难度。"""

    def __init__(self, eligible):
        self.eligible = eligible
        self.levels = [0]*4
        self.mastered = [-1]*4

    def groups(self):
        result = [(FLAT, 0)]
        if self.mastered[FLAT] == 0:
            for c in (UP, DOWN, ROUND):
                level = self.levels[c]
                if c == ROUND and level > min(self.mastered[UP], self.mastered[DOWN]):
                    continue
                if (c, level) in self.eligible:
                    result.append((c, level))
        return result

    def update(self, reports):
        if [(r["course"], r["level"]) for r in reports] != self.groups():
            raise ValueError("Incomplete validation groups")
        for row in reports:
            c, level, total = row["course"], row["level"], row["total"]
            enough = row["distinct_initial_conditions"] >= 100
            rate = row["success"]/total
            row["threshold"] = threshold(c, level)
            row["passed"] = (enough and rate >= row["threshold"]
                             and (c != FLAT or min(row["stop"], row["final_stop"]) >= .95*total))
            if row["passed"]:
                self.mastered[c] = level
                if c != FLAT and (c, level+1) in self.eligible:
                    self.levels[c] += 1
            elif enough and rate < .65:
                self.mastered[c] = min(self.mastered[c], level-1)
                if level and (c, level-1) in self.eligible:
                    self.levels[c] -= 1
        self.levels[ROUND] = min(self.levels[ROUND], max(0, min(self.mastered[UP], self.mastered[DOWN])))

    def unavailable(self):
        return [[c, level] for c in (UP, DOWN, ROUND) for level in range(len(LEVELS))
                if (c, level) not in self.eligible]


class Visits:
    """在本回合所有有效的发令前状态上做均匀无放回采样，仅保留最高的随机优先级。"""

    fields = ("qpos", "qvel", "motor", "loaded", "clip", "tick", "history", "reference")

    def __init__(self, capacity, device, seed):
        self.capacity = capacity
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.score = torch.empty(0, device=device)
        self.rows = {}

    @torch.no_grad()
    def __call__(self, snapshot):
        active = snapshot["active"]
        key = torch.rand(len(active), device=active.device, generator=self.generator)
        # 先截取本拍候选，避免复制所有槽位的全量历史。失败和终态后的行不进入样本。
        keys, lane = key.masked_fill(~active, -1.).topk(min(self.capacity, len(active)))
        pool = torch.cat((self.score, keys))
        self.score, keep = pool.topk(min(self.capacity, len(pool)))
        for k in self.fields:
            batch = snapshot[k].index_select(0, lane)
            if k in self.rows:
                batch = torch.cat((self.rows[k], batch))
            self.rows[k] = batch.index_select(0, keep)

    def validated(self, relabel, train_clips, course, level):
        good = self.score >= 0
        batch = {k: x[good].cpu() for k, x in self.rows.items()}
        rows, targets = [], []
        for i, clip in enumerate(batch["clip"].tolist()):
            if clip not in train_clips:
                raise ValueError("Relabeling a held-out clip is forbidden")
            target = relabel(clip, int(batch["tick"][i]), *(batch[k][i].numpy().copy()
                                                            for k in ("qpos", "qvel", "motor", "loaded")))
            if target is not None:
                value = torch.as_tensor(target, dtype=torch.float32)
                if value.shape != (12,) or not value.isfinite().all():
                    raise ValueError("Invalid verified PD target")
                rows.append(i)
                targets.append(value.clone())
        result = {k: v[rows] for k, v in batch.items()}
        result.update(action=torch.stack(targets) if targets else torch.empty(0, 12), course=course, level=level)
        return result, len(batch["clip"])


def rollout(sim, policy, data, group, split, num_envs, seed, *, observer=None, max_steps=None):
    if observer is not None and split != 0:
        raise ValueError("A held-out simulation must not collect training labels")
    course, level = group
    clips = data.clip[(data.split == split) & data.valid &
                      (data.course == course) & (data.level == level)].unique()
    if not len(clips):
        raise ValueError("No eligible trajectory")
    lanes = torch.arange(num_envs, device=clips.device)
    indices = clips[(lanes + seed) % len(clips)]
    report = sim.evaluate(policy.eval(), course, level, clip_id=indices, observer=observer,
                          max_steps=max_steps, seed=seed)
    return report, set(clips.tolist())
