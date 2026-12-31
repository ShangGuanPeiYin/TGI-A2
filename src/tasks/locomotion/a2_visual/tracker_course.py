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
    """在发令前分别对可达的偏差段、近换足段、所有状态做优先级抽样。"""

    fields = ("qpos", "qvel", "motor", "loaded", "clip", "tick", "history", "reference")
    strata = ("boundary", "switch", "uniform")

    def __init__(self, capacity, device, seed):
        self.capacity = capacity
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.score = torch.full((3, capacity), -1., device=device)
        self.offset = torch.arange(3, device=device)[:, None]*capacity
        self.rows = {}
        self.previous = self.changed = None
        self.counts = torch.zeros(4, device=device, dtype=torch.long)

    @torch.no_grad()
    def __call__(self, snapshot):
        ref, load, active = snapshot["reference"], snapshot["loaded"], snapshot["active"]
        root = ref[:, 0, 24:27].norm(dim=1)
        joint = (snapshot["qpos"][:, 7:]-ref[:, 0, :12]).abs().amax(1)
        error = torch.maximum(root/.025, joint/.12)
        possible = active & (error < 1.)
        changed = ((load != self.previous).any(1) if self.previous is not None
                   else torch.zeros_like(active))
        near = changed | (ref[:, 0, 45:] != ref[:, 1, 45:]).any(1)
        if self.changed is not None:
            near |= self.changed
        self.previous, self.changed = load.clone(), changed
        masks = torch.stack((possible & (error >= .5), possible & near, possible))
        self.counts[:3] += masks.sum(1)
        self.counts[3] += active.sum()
        # 各层独立随机键，全量层也负责补位；流式保留全回合最高的 K 个键。
        key = torch.rand(masks.shape, device=active.device, generator=self.generator)
        pool = torch.cat((self.score, key.masked_fill(~masks, -1.)), 1)
        n = self.capacity
        self.score, ids = pool.topk(n, 1)
        index = torch.where(ids < n, ids+self.offset, ids+2*n).flatten()
        for k in self.fields:
            x = snapshot[k]
            if k not in self.rows:
                self.rows[k] = x.new_zeros((3*n, *x.shape[1:]))
            self.rows[k] = torch.cat((self.rows[k], x)).index_select(0, index)

    @staticmethod
    def _identity(rows):
        # 相同时刻的不同实际状态允许共存，重复的物理来态仅重算一次。
        return torch.cat((rows["clip"][:, None], rows["tick"][:, None], rows["qpos"],
                          rows["qvel"], rows["motor"]), 1)

    def _select(self, previous):
        pool = {k: x.cpu() for k, x in self.rows.items()}
        identities = [self._identity(r) for r in previous] + [self._identity(pool)]
        _, inverse = torch.cat(identities).unique(dim=0, return_inverse=True)
        n = self.capacity
        seen = set(inverse[:-3*n].tolist())
        unique = inverse[-3*n:].reshape(3, n).tolist()
        picks, strata = [], []
        for i, eligible in enumerate((self.score >= 0).cpu().tolist()):
            quota = (n//2, n//4, n-len(picks))[i]
            for j, valid in enumerate(eligible):
                if not valid or not quota:
                    break
                key = unique[i][j]
                if key not in seen:
                    seen.add(key)
                    picks.append(i*n+j)
                    strata.append(i)
                    quota -= 1
        batch = {k: x[picks] for k, x in pool.items()}
        batch["stratum"] = torch.tensor(strata, dtype=torch.long)
        return batch

    def validated(self, relabel, train_clips, course, level, previous=()):
        batch = self._select(previous)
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
        counts = self.counts.tolist()
        stats = dict(active=counts[3], eligible=counts[2], tried=len(batch["clip"]), accepted=len(rows))
        for j, name in enumerate(self.strata):
            stats[name] = dict(eligible=counts[j], tried=int((batch["stratum"] == j).sum()),
                               accepted=int((result["stratum"] == j).sum()))
        for key, source in (("tried_ticks", batch), ("accepted_ticks", result)):
            t = source["tick"]
            stats[key] = dict(before_40=int((t < 40).sum()), at_40_79=int(((t >= 40) & (t < 80)).sum()),
                              at_80_plus=int((t >= 80).sum()))
        return result, stats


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
