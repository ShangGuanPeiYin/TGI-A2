# Copyright (c) 2026-2027 zh
"""运动跟踪器自然起点评估、独立课程升降和自主访问状态的采样与重标。"""

from collections import Counter

import torch

from .tracker_windows import AUX_WIDTH, WINDOW
from .course import DOWN, FLAT, LEVELS, ROUND, UP


STRIDE = 11


def event_codes(data):
    """往返分开上行 0–4、平台换向 5、返程 6–10，避免同名事件互相挤占。"""
    phase = data.event
    journey = data.course == ROUND
    if not journey.any():
        return data.course*STRIDE+phase
    turn = journey & (phase == 0) & (phase.roll(1) == 4) & (data.tick > 0)
    returning = turn.cumsum(0)
    returning = returning > returning[data.starts[data.clip]]
    x = data.bank.qpos[:, :, 0]
    pause = (x.amax(1)[data.clip]-x[data.clip, data.tick] <= .05) & journey
    local = torch.where(returning, phase+6, phase)
    return data.course*STRIDE+torch.where(pause, 5, local)


def eligible_groups(data):
    """每个几何都需要独立的训练、验证和测试示范，按完整轨迹隔离。"""
    if data.valid.dtype != torch.bool or not ((data.split >= 0) & (data.split <= 3)).all():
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


def passed(row):
    c = row["course"]
    n = row["total"]
    return (row["distinct_initial_conditions"] >= 100 and
            row["stable"]/n >= threshold(c, row["level"]) and
            (c != FLAT or min(row["stop"], row["final_stop"]) >= .95*n))


def rank(reports):
    """先比较自然起步的稳定完成度，再按实测换足与姿态区分尚不能完成的权重。"""
    # 已掌握的课程守住门槛即可，新任务的实际进步优先于平地通过率的小幅波动。
    learning = [r for r in reports if not passed(r)]
    return (len(reports)-len(learning),
            sum(r["stable"]/r["total"] for r in learning),
            sum(r["success"]/r["total"] for r in learning),
            sum(r["up"]+r["down"] for r in learning),
            sum(r["forward_swaps"]+r["backward_swaps"] for r in learning),
            sum(r["stable"]/r["total"] for r in reports),
            -sum(r["peak_rotation_error_deg"] for r in reports),
            -sum(r["peak_rate_error"] for r in reports),
            -sum(r["unsupported_steps"] for r in reports))


class TrackerCourse:
    """保留平地回练，两条独立单向课的已掌握难度限制往返难度。"""

    def __init__(self, eligible):
        self.eligible = eligible
        self.levels = [0]*4
        self.gaps = {}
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
            rate = row["stable"]/total
            row["threshold"] = threshold(c, level)
            row["passed"] = passed(row)
            if row["passed"]:
                self.mastered[c] = level
                if c != FLAT and (c, level+1) in self.eligible:
                    self.levels[c] += 1
            elif enough and rate < .65:
                self.mastered[c] = min(self.mastered[c], level-1)
                if level and (c, level-1) in self.eligible:
                    self.levels[c] -= 1
        self.levels[ROUND] = min(self.levels[ROUND], max(0, min(self.mastered[UP], self.mastered[DOWN])))

    def checks(self):
        current = self.groups()
        return current+[(c, level) for c, level in enumerate(self.mastered)
                        if level >= 0 and (c, level) not in current]

    def retreat(self, reports):
        for row in reports:
            c, level = row["course"], row["level"]
            if row["distinct_initial_conditions"] >= 100 and row["stable"]/row["total"] < .65:
                self.mastered[c] = min(self.mastered[c], level-1)
                self.levels[c] = min(self.levels[c], max(0, level-1))
        self.levels[ROUND] = min(self.levels[ROUND], max(0, min(self.mastered[UP], self.mastered[DOWN])))

    def unavailable(self):
        return [[c, level] for c in (UP, DOWN, ROUND) for level in range(len(LEVELS))
                if (c, level) not in self.eligible]


def _allocate(budget, weights):
    """按最大余数法分配整数名额，不改变全局总数。"""
    total = sum(weights.values())
    ideal = {k: v*budget/total for k, v in weights.items()}
    result = {k: int(value) for k, value in ideal.items()}
    extra = budget-sum(result.values())
    for key in sorted(ideal, key=lambda k: result[k]-ideal[k])[:extra]:
        result[key] += 1
    return result


class CollectionPlan:
    """按训练轨迹实际出现的事件分配同一批环境及重标额度。每任务仅有一个活动档。"""

    def __init__(self, data, course, size, budget, seed):
        groups = course.groups()
        self.events = event_codes(data)
        clips = {}
        self.locations = {}
        for c, level in groups:
            mask = (data.split == 0) & (data.course == c) & (data.level == level)
            clips[c] = data.clip[mask & data.valid].unique().tolist()
            # 同类事件可在同一长梯出现多次，按各连续区段起点恢复，避免重复第一阶。
            starts = mask & ((data.tick == 0) | (self.events != self.events.roll(1)))
            for clip, tick, event in torch.stack((data.clip[starts], data.tick[starts],
                                                  self.events[starts]), 1).tolist():
                self.locations.setdefault(event, []).append((clip, tick))
        self.training = set().union(*clips.values())
        self.groups = groups
        self.gaps = course.gaps
        self.levels = dict(groups)
        weights = {}
        for code in self.locations:
            c = code//STRIDE
            count = sum(k//STRIDE == c for k in self.locations)
            gap, _ = self.gap(code)
            weights[code] = (2. if c == DOWN else 1.)*(1.+gap)/count
        self.quota = _allocate(budget, weights)
        self.replans = _allocate(min(256, (budget+7)//8), self.quota)
        self.lanes = _allocate(size, weights)
        rng = torch.Generator().manual_seed(seed)
        rows = []
        for code, n in self.lanes.items():
            _, advance = self.gap(code)
            locations = self.locations[code]
            natural = sorted({clip for clip, _ in locations})
            for i in range(n):
                clip, at = locations[(seed+i) % len(locations)]
                # 每个阶段保留自然起步和事件附近练习，其余起点逐步回推至前面的支撑阶段。
                if i % 4 == 0 or at == 0:
                    clip, at = natural[(seed+i//4) % len(natural)], 0
                elif i % 4 != 1:
                    at = max(0, at-advance)
                rows.append((clip, at, code))
        order = torch.randperm(size, generator=rng)
        pool = torch.tensor(rows, dtype=torch.long)[order].to(data.clip.device)
        self.clip, self.start, self.target = pool.unbind(1)

    def gap(self, code):
        return self.gaps.get((code, self.levels[code//STRIDE]), (0., 0))

    def feedback(self, data, outcome, visits, stats):
        """仅把训练到达和失败用于下次补采。自然验证门控与此路径分离。"""
        end = self.events[data.starts[self.clip]+outcome["final_tick"]]
        failed = outcome["failure"] != 0
        for code, row in stats.items():
            requested = self.target == code
            n = self.lanes[code]
            reached = int((requested & visits.reached).sum())
            failed_here = (end == code) & failed
            failures = int((requested & failed_here).sum())
            gap = 1.-min(row["accepted"]/max(1, self.quota[code]*.25), 1.)
            gap += (1.-reached/n if n else 1.)+min(1., failures/max(n, 1))
            _, earlier = self.gap(code)
            # 失败或空桶时保留局部起点，并另取更早的可恢复来态；掌握后逐步串联。
            if not row["accepted"] or row["rejected"]:
                earlier = min(8192, earlier+10)
            elif reached == n and not failures:
                earlier = min(8192, max(20, earlier*2))
            self.gaps[code, self.levels[code//STRIDE]] = (gap, earlier)
            row.update(requested=n, natural=int((requested & (self.start == 0)).sum()),
                       entered_window=int((requested & visits.entered).sum()), reached=reached,
                       target_failures=failures, failed_here=int(failed_here.sum()), next_gap=gap, next_lead=earlier,
                       policy_steps=int(outcome["policy_steps"][requested].sum()))


class Visits:
    """按真实访问事件流式抽样。分开近参考和偏离状态，空桶不能让起步样本挤占。"""

    fields = ("qpos", "qvel", "motor", "loaded", "clip", "tick", "history", "reference",
              "feet", "anchor", "contact", "warmstart")

    def __init__(self, data, plan, seed):
        self.data, self.plan = data, plan
        device = plan.clip.device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.reached = torch.zeros_like(plan.clip, dtype=torch.bool)
        self.entered = torch.zeros_like(self.reached)
        self.counts = torch.zeros(4*STRIDE, device=device, dtype=torch.long)
        self.eligible = torch.zeros_like(self.counts)
        self.previous = None
        self.rows = {}
        # 每层保留额外候选供全状态去重。按紧凑槽位存储历史，显存只随候选总量增长。
        bins = {2*k+i: 2*v for k, q in plan.quota.items()
                for i, v in enumerate((q, plan.replans[k])) if v}
        self.width = max(bins.values())
        self.keys = torch.tensor(list(bins), device=device)[:, None]
        self.bucket = torch.tensor([key for key, n in bins.items() for _ in range(n)], device=device)
        self.row = torch.tensor([i for i, n in enumerate(bins.values()) for _ in range(n)], device=device)
        self.rank = torch.tensor([j for n in bins.values() for j in range(n)], device=device)
        self.score = torch.zeros_like(self.bucket, dtype=torch.float32)

    @torch.no_grad()
    def __call__(self, snapshot):
        ref, load, active = snapshot["reference"], snapshot["loaded"], snapshot["active"]
        index = self.data.starts[snapshot["clip"]]+snapshot["tick"]
        event = self.plan.events[index]
        requested = active & (event == self.plan.target)
        self.entered |= requested
        # 进入参考时窗不等于实际登阶。至少一只目标足须确实在相应层承重。
        tread, count = snapshot["tread"], snapshot["geometry"][:, 2]
        course, local = event//STRIDE, event % STRIDE
        down = (course == DOWN) | (local >= 6)
        phase = torch.where(local >= 6, local-6, local)
        moved = torch.where(down[:, None], count[:, None]-tread, tread)
        first = torch.where(down, (load[:, 2:] & (moved[:, 2:] >= 1)).any(1),
                            (load[:, :2] & (moved[:, :2] >= 1)).any(1))
        second = (load[:, 2:] & (moved[:, 2:] >= 2)).any(1)
        follow = torch.where(down, (load[:, :2] & (moved[:, :2] >= 1)).any(1),
                             (load[:, 2:] & (moved[:, 2:] >= 1)).any(1))
        exit_support = (moved == count[:, None]).all(1) & load.any(1)
        aligned = (ref[:, 0, 24:27].norm(dim=1) <= .025) & load.any(1)
        observed = torch.where((course == FLAT) | (phase == 0) | (phase == 5), aligned,
                               torch.where(phase == 1, first, torch.where(phase == 2, second,
                                           torch.where(phase == 3, follow, exit_support))))
        self.reached |= requested & observed
        self.counts.scatter_add_(0, event, active.long())
        root = ref[:, 0, 24:27].norm(dim=1)
        joint = (snapshot["qpos"][:, 7:]-ref[:, 0, :12]).abs().amax(1)
        error = torch.maximum(root/.025, joint/.12)
        far = (error >= 1.) | (load != ref[:, 0, 45:].bool()).any(1)
        switch = (ref[:, 0, 45:] != ref[:, 1, 45:]).any(1)
        if self.previous is not None:
            switch |= (load != self.previous).any(1)
        self.previous = load.clone()
        # 先排除重规划也必然拒绝的状态。实际支撑和姿态由物理解算入口再严格检查。
        possible = active & (root <= .08) & (joint <= .32) & (load.sum(1) >= 2)
        self.eligible.scatter_add_(0, event, possible.long())
        # 加权蓄水池更偏向换足边界与刚偏离的状态。
        weight = 1.+2.*switch+2.*((error >= .5) & (error < 1.5))
        key = torch.rand(active.shape, generator=self.generator, device=active.device).pow(1./weight)
        new = torch.cat((self.score, key*possible))
        bins = torch.cat((self.bucket, event*2+far))
        top = torch.where(self.keys == bins, new, -1.).topk(self.width, 1).indices
        keep = top[self.row, self.rank]
        self.score = new[keep]
        for k in self.fields:
            x = snapshot[k]
            if k not in self.rows:
                self.rows[k] = x.new_zeros((len(keep), *x.shape[1:]))
            self.rows[k] = torch.cat((self.rows[k], x)).index_select(0, keep)

    @staticmethod
    def _identity(rows):
        return torch.cat([rows[k].flatten(1).float() for k in ("qpos", "qvel", "motor", "history",
                                                               "loaded", "anchor", "contact", "warmstart")] +
                         [rows["clip"][:, None], rows["tick"][:, None]], 1)

    def _select(self, previous):
        pool = {k: x.cpu() for k, x in self.rows.items()}
        identities = [self._identity(r) for r in previous]+[self._identity(pool)]
        _, inverse = torch.cat(identities).unique(dim=0, return_inverse=True)
        n = len(self.score)
        seen = set(inverse[:-n].tolist())
        bins, valid = self.bucket.tolist(), (self.score > 0).tolist()
        taken, picks = Counter(), []
        # 先保留偏离域名额，空余仅由同一事件的近域补齐。
        for i in sorted(range(n), key=lambda i: -int(bins[i] % 2)):
            code, far = divmod(bins[i], 2)
            cap = self.plan.replans[code] if far else self.plan.quota[code]
            if valid[i] and taken[code] < cap and int(inverse[i-n]) not in seen:
                seen.add(int(inverse[i-n]))
                taken[code] += 1
                picks.append(i)
        result = {k: x[picks] for k, x in pool.items()}
        result["stratum"] = self.bucket.cpu()[picks]//2
        return result

    def validated(self, relabel, previous):
        batch = self._select(previous)
        values = []
        stats = {code: dict(active=int(self.counts[code]), eligible=int(self.eligible[code]),
                            quota=n, tried=0, accepted=0, rejected=0,
                            replan_limit=self.plan.replans[code], replanned=0, local=0, replan=0, reasons={})
                 for code, n in self.plan.quota.items()}
        for i, clip in enumerate(batch["clip"].tolist()):
            if clip not in self.plan.training:
                raise ValueError("Relabeling a held-out clip is forbidden")
            code = int(batch["stratum"][i])
            row = stats[code]
            row["tried"] += 1
            observation = {k: batch[k][i].numpy().copy() for k in
                           ("qpos", "qvel", "motor", "loaded", "feet", "anchor", "contact", "warmstart")}
            allow = row["replanned"] < row["replan_limit"]
            result = relabel.recover(clip, int(batch["tick"][i]), allow_replan=allow, **observation)
            if result.attempted_replan and not allow:
                raise RuntimeError("Replanning exceeded its event budget")
            row["replanned"] += int(result.attempted_replan)
            if result.action is None:
                row["rejected"] += 1
                reasons = row["reasons"]
                reasons[result.reason] = reasons.get(result.reason, 0)+1
                continue
            if result.method not in ("local", "replan"):
                raise ValueError("Invalid PD recovery method")
            action = torch.as_tensor(result.action, dtype=torch.float32).clone()
            aux = torch.as_tensor(result.aux, dtype=torch.float32).clone()
            valid = torch.as_tensor(result.aux_valid).clone()
            if (action.shape != (12,) or not action.isfinite().all() or aux.shape != (WINDOW, AUX_WIDTH)
                    or not aux.isfinite().all() or valid.shape != (WINDOW,) or valid.dtype != torch.bool
                    or not valid[0] or ((aux[valid, -4:] < 0) | (aux[valid, -4:] > 1)).any()):
                raise ValueError("Invalid physically verified response")
            row["accepted"] += 1
            row[result.method] += 1
            values.append((i, action, aux, valid))
        for row in stats.values():
            row["unused_replans"] = row["replan_limit"]-row["replanned"]
        rows = []
        if values:
            ids, actions, targets, valid = zip(*values, strict=True)
            result = {k: x[list(ids)] for k, x in batch.items()}
            result.update(action=torch.stack(actions), aux=torch.stack(targets), aux_valid=torch.stack(valid))
            for c, level in self.plan.groups:
                match = result["stratum"]//STRIDE == c
                if match.any():
                    rows.append(dict(course=c, level=level, **{k: v[match] for k, v in result.items()}))
        return rows, stats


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
