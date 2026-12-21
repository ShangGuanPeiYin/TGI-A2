# Copyright (c) 2026-2027 zh
"""真实训练和独立验收共用的逐回合承重、交接和姿态判据。"""
import math
from typing import NamedTuple

import torch

from .a2_course import front_shank_dz
from .reference_state import LEG_CONTACT_FORCE, POSE, VELOCITY_HEADING


FLAT_SHANK_DZ = .275 * math.sin(math.radians(10.))


def front_posture_pass(count, rate, mean):
    return ((count > 0) & (rate <= .20) & (mean >= .095)).all(dim=-1)


def episode_posture(count, flat, dz_sum):
    denom = count.clamp_min(1)
    return front_posture_pass(count, flat / denom, dz_sum / denom)


def _transfer(overlap, four_run, count, active, pair, dt):
    # 两次对角双撑之间只允许三足或四足过渡。失载后重新四撑也不能补记。
    broken = ~active | ((pair == 0) & (count < 3))
    eligible = ~broken & (overlap >= 0.)
    best = torch.where(eligible, torch.maximum(overlap, four_run * dt), -1.)
    return torch.where(pair != 0, 0., best), best >= .04 - 1e-6


class TrotSummary(NamedTuple):
    frames: torch.Tensor
    diagonal: torch.Tensor
    stair_hz: torch.Tensor
    max_hz: torch.Tensor
    hz_max: torch.Tensor
    spread: torch.Tensor
    mean_interval: torch.Tensor
    interval_cv: torch.Tensor
    coordinated: torch.Tensor


class TrotQuality:
    """仅在楼梯有效区间累计。不同环境独立重置，不跨回合拼接交接事件。"""

    def __init__(self, template):
        self.counts = template.new_zeros(13, len(template))
        (self.ticks, self.pair_a, self.pair_b, self.under_two, self.four, self.switches,
         self.last_pair, self.last_switch, self.elapsed_sum, self.square_sum, self.four_run,
         self.overlap, self.safe_switch) = self.counts.unbind()
        self.events = template.new_zeros(len(template), 4)

    def reset(self, ids):
        self.counts[:, ids] = 0.
        self.events[ids] = 0.

    def add(self, active, feet, landed, dt):
        self.events += landed & active[:, None]
        self.ticks += active
        count = feet.sum(1)
        two = active & (count == 2)
        aa = two & feet[:, 0] & feet[:, 3]
        bb = two & feet[:, 1] & feet[:, 2]
        self.pair_a += aa
        self.pair_b += bb
        self.under_two += active & (count < 2)
        self.four += active & (count == 4)
        pair = aa.float() - bb.float()
        switched = pair * self.last_pair < 0
        interval = (self.ticks - self.last_switch) * dt * (switched & (self.switches > 0))
        self.elapsed_sum += interval
        self.square_sum += interval.square()
        self.last_switch.copy_(torch.where(switched, self.ticks, self.last_switch))
        self.four_run.copy_((self.four_run + 1.) * (active & (count == 4)))
        overlap, safe = _transfer(self.overlap, self.four_run, count, active, pair, dt)
        self.overlap.copy_(overlap)
        self.safe_switch += switched & safe
        self.switches += switched
        self.last_pair.copy_(torch.where(pair != 0, pair, self.last_pair))

    def summary(self, rise, down, dx, ticks, speed, dt, *, paced, ids=slice(None)):
        """外部参数仅传待结算的回合。验证时一次读全批，训练时只取已结束行。"""
        frames = self.ticks[ids].clamp_min(1)
        diagonal = (self.pair_a[ids] + self.pair_b[ids]) / frames
        stair_hz = self.events[ids] / (frames[:, None] * dt)
        hz_max = stair_hz.amax(1)
        spread = hz_max - stair_hz.amin(1)
        switches = self.switches[ids]
        intervals = (switches - 1.).clamp_min(1.)
        mean_interval = self.elapsed_sum[ids] / intervals
        variance = (self.square_sum[ids] / intervals - mean_interval.square()).clamp_min(0.)
        interval_cv = variance.sqrt() / mean_interval.clamp_min(dt)
        if paced:
            difficulty = ((rise - .08) / .09).clamp(0., 1.)
            max_hz = 2.8 - difficulty * torch.where(down, 1.1, .9)
        else:
            max_hz = torch.where(rise >= .17, torch.where(down, 1.7, 1.9), 2.8)
        coordinated = ((diagonal >= .42) & (torch.minimum(self.pair_a[ids], self.pair_b[ids]) >= .14 * frames)
                       & (self.under_two[ids] <= .08 * frames) & (switches >= 3)
                       & (stair_hz.amin(1) > 0.) & (hz_max <= max_hz))
        if paced:
            transfer_rate = self.safe_switch[ids] / switches.clamp_min(1.)
            coordinated &= ((spread <= .9 - .4 * difficulty)
                            & (mean_interval >= .20 + .08 * difficulty)
                            & (interval_cv <= .75 - .20 * difficulty)
                            & (transfer_rate >= .40 * difficulty)
                            & (switches >= .8 * frames * dt)
                            & ((dx / (ticks.clamp_min(1) * dt) - speed.abs()).abs() <= .12))
        return TrotSummary(frames, diagonal, stair_hz, max_hz, hz_max, spread, mean_interval, interval_cv, coordinated)


class GuidedTrot(TrotQuality):
    """SGS 按单回合记录姿态与 Trot。独立晋级额外检查全组前腿姿态。"""

    def __init__(self, template):
        super().__init__(template)
        self.samples, self.flat, self.dz_sum = template.new_zeros(3, len(template), 2).unbind()
        self.rejected = torch.zeros_like(template, dtype=torch.bool)
        self.episode_ticks, self.travel, self.commanded = template.new_zeros(3, len(template)).unbind()

    def reset(self, ids):
        super().reset(ids)
        for field in (self.samples, self.flat, self.dz_sum, self.rejected, self.episode_ticks, self.travel, self.commanded):
            field[ids] = 0

    def observe(self, before, final, support, local_x, foot_x, first_x, exit_x, family, dx, dt):
        active = (family >= 2) & (local_x >= first_x - .3) & (local_x < exit_x)
        landed = final.memory[:, -4:].bool() & ~before.memory[:, -4:].bool()
        self.add(active, support, landed, dt)
        vx, vy, vz = final.physical[:, VELOCITY_HEADING].unbind(1)
        yaw = final.physical[:, POSE.stop - 1]
        longitudinal = vx * yaw.cos() - vy * yaw.sin()
        self.rejected |= ((longitudinal.abs() > 1.) | (-vz > 1.)
                          | (final.physical[:, LEG_CONTACT_FORCE].squeeze(-1) >= 1.))
        loaded = (support[:, :2] & (family == 2)[:, None]
                  & (foot_x >= first_x[:, None]) & (foot_x < exit_x[:, None]))
        dz = front_shank_dz(final.physical)
        self.samples += loaded
        self.flat += loaded & (dz < FLAT_SHANK_DZ)
        self.dz_sum += torch.where(loaded, dz, 0.)
        self.travel.copy_(dx)
        self.episode_ticks += 1
        # 训练中命令可能重采，速度约束对照整段平均指令。
        self.commanded += before.command[:, 0].abs()
        self.dt = dt

    def passed(self, ids, rise, down, *, paced):
        ticks = self.episode_ticks[ids].clamp_min(1.)
        gait = self.summary(rise, down, self.travel[ids], ticks,
                            self.commanded[ids] / ticks, self.dt, paced=paced, ids=ids)
        posture = episode_posture(self.samples[ids], self.flat[ids], self.dz_sum[ids])
        return gait.coordinated & ~self.rejected[ids] & (down | posture)
