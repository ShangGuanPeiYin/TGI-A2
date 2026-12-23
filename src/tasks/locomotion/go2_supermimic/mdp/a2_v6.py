# Copyright (c) 2026-2027 zh
"""A2 正向上楼与倒退下楼的独立分级、复习比例和保留集晋级规则。"""

import torch

# 行号与 V6_LAYOUTS 对应。新上行从 8 cm 重练，20 cm 需单独通过连续 40 级。
UP = (9, 12, 14, 15, 16, 17)
POSTURE_UP = (4, 6, 7, 8, 9, 12, 14, 13, 15, 16, 17)
OLD_DOWN = (4, 5, 6, 7, 8) + UP
DOWN = (4, 5, 6, 18, 19, 7, 8) + UP
SPEEDS = ((.3, .5), (-.2, -.3))
TROT_PATH = (4, 5, 6, 18, 19, 7, 8, 12, 10, 14, 13, 15, 16, 17)


PACED_PATH = (4, 20, 5, 6, 18, 19, 7, 21, 22, 8, 23, 24, 12, 10, 14, 13, 15, 16, 17)


def trot_speeds(rise, down):
    """升高后逐步减速。训练按两端之间采样，验收分别检查两端。"""
    if rise <= .11:
        return (-.30, -.24) if down else (.30, .40)
    if rise <= .14:
        return (-.26, -.20) if down else (.25, .32)
    return (-.22, -.18) if down else (.20, .25)


def stall_features(memory, dt):
    """与 stall_step 共用最远进度、锚点和计时，两个剩余量均缩放到 [0, 1]。"""
    farthest, anchor, ticks = memory.unbind(-1)
    return torch.stack((1. - ticks / round(3. / dt), 1. - (farthest - anchor) / .08), -1).clamp(0., 1.)


def stall_step(anchor, clock, progress, steps, vx, dt, *, reverse):
    """真实与想象共用最远纵向进展，来回摆动不重复清零。"""
    active = vx.abs() > .05 if reverse else vx > .25
    moving = (steps > round(2. / dt)) & active
    restart = ~moving | (progress - anchor >= .08)
    anchor = torch.where(restart, progress, anchor)
    clock = torch.where(restart, 0, clock + 1)
    return anchor, clock, clock >= round(3. / dt)


class ReverseSchedule:
    def __init__(self, device, rows=20, *, posture=False, trot=False, tgi=False):
        if trot and not posture:
            raise ValueError("Stair trot requires the posture course")
        self.paced = rows == 25
        self.tgi = tgi
        if self.paced and not trot or posture and rows not in (20, 25):
            raise ValueError("Ascent posture course requires a 20-row terrain or a 25-row paced trot terrain")
        self.posture = posture
        self.paths = (POSTURE_UP if posture else UP, OLD_DOWN if rows == 18 else DOWN)
        self.trot = trot
        if trot:
            self.paths = (PACED_PATH if self.paced else TROT_PATH,) * 2
        self.cdf = torch.zeros(2, rows, device=device)
        self.reset()

    def reset(self):
        self.stage = [0, 0]
        self.highest = [0, 0]
        self.streak = [0, 0]
        self.best = [-1, -1]
        self.stale = [0, 0]
        self.done = [False, False]
        self.refresh()

    def refresh(self):
        for i, path in enumerate(self.paths):
            current = self.stage[i]
            level = path[current]
            review = path[:current]
            # 上楼增加低阶姿态练习和连续长梯，倒退从已经掌握的高度复习。
            if self.trot:
                review += (0, 1, 2, 3)
                if current >= path.index(12):
                    review += (9, 11)
            elif self.posture and i == 0 and current:
                # 复习低阶，12、13 cm 的行号在末尾，不能用行号判断高度。
                review += (0, 1, 2, 3, 5)
                if current >= 2:
                    review += (18, 19)
            elif self.cdf.shape[1] == 20 and current:
                review += tuple(range(9 if i == 0 else 4))
                if 14 in review or (i == 0 and level == 14):
                    review += (13,)
            weights = torch.zeros_like(self.cdf[i])
            if not current:
                weights[level] = 1.
            else:
                # 加入新高度时先复习 20 cm，后续混采已经通过的布局。
                share = .2 if level == 15 else .6
                weights[list(review)] = (1. - share) / len(review)
                weights[level] = share
            # 回退后继续少量练习曾到达的难度，首次开始时不提前投放高阶。
            last_row = max((*review, level))
            if self.posture and current < self.highest[i]:
                last_row = max(last_row, path[current + 1])
                weights *= .9
                weights[path[current + 1]] += .1
            self.cdf[i] = weights.cumsum(0).clamp_max(1.)
            # 12、13 cm 的行号大于后续目标行，不能提前截断它们的复习概率。
            self.cdf[i, last_row:] = 1.

    def targets(self):
        return [path[self.stage[i]] for i, path in enumerate(self.paths)]

    def sample(self, family, draw):
        return (draw[:, None] >= self.cdf[(family == 3).long()]).sum(1)

    def update(self, counts):
        """各方向以两档速度中较差的受控通过数决策，满分为 32。"""
        for i, pair in enumerate(counts):
            score = min(pair)
            # 仅放宽 15 cm 到长梯之前的过渡档，40 级与更高档仍按原标准。
            transition = self.tgi and self.paced and PACED_PATH.index(21) <= self.stage[i] < PACED_PATH.index(13)
            passed = score >= (24 if transition else 26)
            if self.done[i] and passed:
                continue
            self.done[i] = False
            self.streak[i] = self.streak[i] + 1 if passed else 0
            self.stale[i] = 0 if score > self.best[i] or passed else self.stale[i] + 1
            self.best[i] = max(self.best[i], score)
            if self.streak[i] == 2 or (transition and score >= 28):
                if self.stage[i] + 1 < len(self.paths[i]):
                    self.stage[i] += 1
                    self.highest[i] = max(self.highest[i], self.stage[i])
                else:
                    self.done[i] = True
                self.streak[i], self.best[i], self.stale[i] = 0, -1, 0
            elif self.posture and self.stage[i] and self.stale[i] >= 4:
                self.stage[i] -= 1
                self.streak[i], self.best[i], self.stale[i] = 0, -1, 0
        self.refresh()
        return max(self.stale) >= 3

    def state_dict(self):
        state = dict(stage=self.stage.copy(), streak=self.streak.copy(), best=self.best.copy(),
                     stale=self.stale.copy(), done=self.done.copy())
        if self.posture:
            state["highest"] = self.highest.copy()
        if self.trot:
            state["trot"] = True
        if self.paced:
            state["paced"] = True
        return state

    def load_state_dict(self, state, *, extend=False):
        if "paced" in state and not self.paced:
            raise ValueError("Paced checkpoint requires 25 terrain rows")
        if self.paced and "paced" not in state:
            self.reset()
            return
        if self.trot and "trot" not in state:
            # 旧课表的通过次数和最高档不对应新地形，双向均从 8 cm 开始。
            self.reset()
            return
        if not self.trot and "trot" in state:
            raise ValueError("Checkpoint requires trot_course=True")
        if "highest" in state and not self.posture:
            raise ValueError("Checkpoint requires posture_course=True")
        for name in ("stage", "streak", "best", "stale", "done"):
            setattr(self, name, state[name].copy())
        if extend:
            # 旧的上行晋级未检查承重姿态与碰腿，只继承难度，不沿用旧达标次数。
            self.streak[0], self.best[0], self.stale[0], self.done[0] = 0, -1, 0, False
            old = OLD_DOWN[self.stage[1]]
            # 旧课程卡在 14 cm 时补练两个过渡高度，其他阶段按原目标行恢复。
            self.stage[1] = DOWN.index(18 if old == 7 else old)
            if old == 7:
                self.streak[1], self.best[1], self.stale[1], self.done[1] = 0, -1, 0, False
        if self.posture and "highest" not in state:
            # 首次切换只重学上楼，倒退难度保持，清掉停滞计数以重新观察四次。
            self.stage[0] = 0
            self.streak[0], self.best[0], self.done[0] = 0, -1, False
            self.stale = [0, 0]
            self.highest = self.stage.copy()
        elif self.posture:
            self.highest = state["highest"].copy()
        else:
            self.highest = self.stage.copy()
        self.refresh()
