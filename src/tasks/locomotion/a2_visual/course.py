# Copyright (c) 2026-2027 zh
"""按两分支独立分层的策略步配额，按完整路线成功率调整各课难度。"""

import torch

PLATE_WIDTH = .8
THICKNESS = .01
LANDING = 6.
LEVELS = (
    (.10, .30, 1, 2), (.12, .28, 2, 3), (.15, .26, 3, 6),
    (.17, .24, 3, 6), (.18, .23, 3, 6), (.19, .22, 3, 6),
    (.20, .22, 3, 6), (.20, .20, 3, 6), (.20, .20, 8, 12),
    (.20, .20, 16, 20), (.20, .20, 24, 32), (.20, .20, 40, 40),
)
SHARES = ((25, 30, 30, 15), (20, 25, 25, 30), (15, 15, 15, 55))
FLAT, UP, DOWN, ROUND = range(4)


class Curriculum:
    """等长物理步按槽位划分。晋级只统计感知分支从自然起点完成的回合。"""

    def __init__(self, n, available, *, courses=(0, 1, 2, 3), levels=(0, 0, 0, 0), period=0):
        self.courses = tuple(courses)
        self.period = period
        self.levels = list(levels)
        if not courses or len(set(courses)) != len(courses) or not set(courses) <= set(range(4)):
            raise ValueError("Invalid course subset")
        if n % 2 or n < 2 * len(courses):
            raise ValueError("Expected equal branches with at least one lane per course")
        if period not in range(3) or len(levels) != 4 or any(l not in range(len(LEVELS)) for l in levels):
            raise ValueError("Invalid curriculum period or levels")
        self.available = available.detach().cpu().tolist()
        if any(not self.available[c][levels[c]] for c in courses):
            raise ValueError("Missing expert for requested course and level")
        self.n = n
        self.branch = torch.arange(n, device=available.device) // (n // 2)
        self.counts = torch.zeros((2, 4), device=available.device, dtype=torch.long)
        self.streak = [0] * 4
        self.mastered = [-1] * 4

    def assignment(self, ids):
        # 最大余数法，先为小批量验证保留至少一个槽。
        shares = [SHARES[self.period][c] for c in self.courses]
        target = [s * (self.n // 2) / sum(shares) for s in shares]
        slots = [max(1, int(x)) for x in target]
        while sum(slots) != self.n // 2:
            sign = 1 if sum(slots) < self.n // 2 else -1
            k = max(range(len(slots)), key=lambda i: sign * (target[i] - slots[i]))
            slots[k] += sign
        lane = ids % (self.n // 2)
        course = torch.zeros_like(ids)
        for c, count in zip(self.courses, slots, strict=True):
            course = torch.where((lane >= 0) & (lane < count), c, course)
            lane = lane - count
        return course, ids.new_tensor(self.levels)[course]

    def record(self, ids, course, level, natural, success):
        active = natural & self.branch[ids].bool() & (level == ids.new_tensor(self.levels)[course])
        self.counts[0].scatter_add_(0, course, active.long())
        self.counts[1].scatter_add_(0, course, (active & success).long())

    def promote(self):
        total, success = self.counts.tolist()
        for c in self.courses:
            if total[c] < 50:
                continue
            rate = success[c] / total[c]
            self.counts[:, c] = 0
            self.streak[c] = self.streak[c] + 1 if rate >= .85 else 0
            level = self.levels[c]
            if rate < .65 and level and self.available[c][level-1]:
                self.levels[c] -= 1
                self.mastered[c] = min(self.mastered[c], level-1)
            elif self.streak[c] >= 2:
                self.mastered[c] = level
                if c == FLAT and level >= 1 or level+1 >= len(LEVELS) or not self.available[c][level+1]:
                    continue
                if c != ROUND or (self.mastered[0] >= 1 and min(self.mastered[1:3]) >= level+1):
                    self.levels[c] += 1
                    self.streak[c] = 0
        if set(self.courses) == set(range(4)):
            self.period = max(self.period, int(self.mastered[0] >= 1 and min(self.mastered[1:3]) >= 0)
                              + int(min(self.mastered[1:]) >= 7 and self.mastered[0] >= 1))
        return self.period, tuple(self.levels)

    def snapshot(self):
        return dict(courses=self.courses, period=self.period, levels=self.levels.copy(),
                    mastered=self.mastered.copy(), counts=self.counts.clone(), streak=self.streak.copy())

    def resume(self, saved):
        if saved["courses"] != self.courses:
            raise ValueError("Course subset changed")
        self.mastered = list(saved["mastered"])
        self.period = saved["period"]
        self.levels = list(saved["levels"])
        self.streak = list(saved["streak"])
        self.counts.copy_(saved["counts"])
