# Copyright (c) 2026-2027 zh
"""内容：按 ETH A2 控制契约载入盲策略，叠加零初始化的高程观测残差。"""

import hashlib
from itertools import chain
from pathlib import Path

import torch
from torch import Tensor, nn

from agents.supermimic.policy import MoeActor


class EthNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_mean", torch.zeros(1, 45))
        self.register_buffer("_var", torch.ones(1, 45))
        self.register_buffer("_std", torch.ones(1, 45))
        self.register_buffer("count", torch.zeros(()))


class EthBase(nn.Module):
    """严格复用参考实现的原始 ETH 权重、标准化和原始动作单位。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("std", torch.ones(12))
        self.obs_normalizer = EthNormalizer()
        self.mlp = nn.Sequential(nn.Linear(45, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                 nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))
        self.requires_grad_(False)

    @classmethod
    def from_checkpoint(cls, path):
        source = Path(path)
        # 此适配器的零位、观测顺序和尺度仅对应参考加载器指定的公开权重。
        if hashlib.sha256(source.read_bytes()).hexdigest() != "8ee1ee1d3513e57c4348eb3b23977d21f380701fd17ac08c073f8a311a4d6722":
            raise ValueError("ETH A2 source checkpoint does not match the reference controller")
        base = cls()
        base.load_state_dict(torch.load(source, map_location="cpu", weights_only=True)["actor_state_dict"], strict=True)
        return base.eval()

    def forward_eth(self, obs: Tensor) -> Tensor:
        norm = self.obs_normalizer
        return self.mlp(((obs - norm._mean) / norm._std.clamp_min(1e-5)).clamp(-5., 5.))

    def forward(self, current_frame: Tensor) -> Tensor:
        # 机身角速度、重力、命令、关节偏差、关节速度、上一拍实际执行动作。
        return self.forward_eth(torch.cat((current_frame[:, :6], current_frame[:, 42:45], current_frame[:, 6:42]), dim=-1))


class EthResidualActor(MoeActor):
    """A2 控制器以 0.25 rad 为动作单位，组合后只在执行器入口转换一次。"""

    def __init__(self, spec, config, eth_base):
        super().__init__(spec, config)
        self.eth_base = eth_base
        self.cadence_control = False
        self.pitch_brake = False
        # 限幅由阶段进度重建，不给旧检查点添加必填参数。
        self.register_buffer("residual_limit", torch.full((12,), .10 / .25), persistent=False)
        nn.init.zeros_(self.actor.network[-1].weight)
        nn.init.zeros_(self.actor.network[-1].bias)

    def policy_parameters(self):
        return chain(self.encoder.parameters(), self.actor.parameters())

    def residual_action(self, history: Tensor) -> Tensor:
        return self.residual_limit * torch.tanh(self.moe_action(history))

    def eth_action(self, history: Tensor) -> Tensor:
        return self.eth_base(self.framed(history)[:, -1])

    def corrected_base(self, frame: Tensor) -> Tensor:
        return self.eth_base(frame)

    def forward(self, history: Tensor) -> Tensor:
        frames = self.framed(history)
        return self.corrected_base(frames if self.pitch_brake else frames[:, -1]) + self.residual_action(history)


class EthRouteActor(EthResidualActor):
    """路线反馈进入 ETH 速度指令；迁移期间按相同比例混合旧、新控制器。"""

    def __init__(self, spec, config, eth_base, feedback_gain):
        super().__init__(spec, config, eth_base)
        from ..mdp.a2_perception import OBS_TERMS
        self.route_begin = spec.observation_dim - sum(OBS_TERMS) - 3
        self.register_buffer("route_feedback_gain", torch.tensor(float(feedback_gain)))
        self.register_buffer("cruise_scale", torch.tensor(1.12))
        self.register_buffer("target_limit", torch.tensor([.18, .35, .40] * 4) / .25, persistent=False)
        self.register_buffer("v3_limit", torch.tensor([.22, .48, .58] * 4) / .25, persistent=False)
        self.reverse_course = False
        self.reverse_residual = .10
        self.reverse_relief_extra = 0.
        self.pace_mix = 0.
        self.v2_mix = 0.
        self.flat_fraction = .06
        self.flat_scale = 1.07
        self.relief_start, self.relief_end = .02, .07
        self.patch_width = OBS_TERMS[1]
        self.set_cadence_control(False, False)

    def set_cadence_control(self, enabled, full):
        self.cadence_control = enabled
        self.v5_full = full
        self.tilt_start, self.tilt_width = (.12 if full else .16), .06

    def terrain_blend(self, frames: Tensor) -> Tensor:
        """仅用同一帧的可见高度差，忽略未知格和机身的整体升降。"""
        width = self.patch_width
        height = frames[..., -(2 * width + 1):-(width + 1)]
        valid = frames[..., -(width + 1):-1] > .5
        high = height.masked_fill(~valid, -1.5).amax(-1, keepdim=True)
        low = height.masked_fill(~valid, 1.5).amin(-1, keepdim=True)
        return ((high - low - self.relief_start) / (self.relief_end - self.relief_start)).clamp(0., 1.)

    def set_reverse_relief(self, elapsed):
        """只扩展看见高差的倒退动作，首拍与旧策略完全一致。"""
        phase = min(1., max(0., elapsed / 1500.))
        self.reverse_relief_extra = max(0., .65 - self.reverse_residual) * phase**2 * (3. - 2. * phase)

    def residual_fraction(self, history: Tensor) -> Tensor:
        """台阶短暂遮挡时，保留最近五帧的地形或机身俯仰信号。"""
        frames = self.framed(history)
        tilt = ((frames[..., 3:4].abs() - self.tilt_start) / self.tilt_width).clamp(0., 1.)
        relief = self.terrain_blend(frames)
        blend = torch.maximum(relief, tilt).amax(dim=1)
        fraction = self.flat_fraction + (1. - self.flat_fraction) * blend
        if not self.v5_full:
            return fraction
        # 整段历史都不足以计算高差时，不把缺测解释成平地。
        visible = (frames[..., -(self.patch_width + 1):-1] > .5).sum(-1)
        blind = visible.amax(dim=1, keepdim=True) < 2
        fraction = torch.where(blind, 1., fraction)
        if self.reverse_course:
            # 倒退保留冻结基座探步。约束策略和探索的倍率一同随课程放宽。
            reverse = self.reverse_residual + self.reverse_relief_extra * relief.amax(dim=1)
            fraction = torch.where(frames[:, -1, 42:43] < 0., reverse * fraction, fraction)
        return fraction

    def enable_v2(self, elapsed=0):
        self.set_v2_progress(elapsed)

    def set_v2_progress(self, elapsed, *, v3=False):
        # 一千轮内平滑过渡，迁移首拍完全复用旧动作。四腿均按 hip/thigh/calf 排列。
        phase = min(1., max(0., elapsed / 1000.))
        mix = phase * phase * (3. - 2. * phase)
        if v3:
            # V2 的指令纠偏已完全启用，V3 仅插值残差限幅。
            self.v2_mix = 1.
            self.residual_limit.copy_(self.target_limit).lerp_(self.v3_limit, mix)
        else:
            self.v2_mix = mix
            self.residual_limit.fill_(.10 / .25).lerp_(self.target_limit, mix)

    @staticmethod
    def reverse_brake(history: Tensor) -> Tensor:
        """连续三拍倒退且机头仍在上仰才衰减补偿，约 32° 到 44° 平滑过渡。"""
        recent = history[:, -3:]
        # 重力在机体系中的导数为 -ω×g。使用 -g_x 的导数，避免横滚时误读俯仰。
        rising = recent[..., 1] * recent[..., 5] - recent[..., 2] * recent[..., 4]
        height = ((-recent[..., 3] - .53) / .165).clamp(0., 1.)
        rate = ((rising - .05) / .45).clamp(0., 1.)
        strength = (height * rate * (recent[..., 42] < 0.)).amin(1)
        return strength.square() * (3. - 2. * strength)

    def _route_frame(self, frame: Tensor, low_speed_scale: float, brake: Tensor | None = None) -> Tensor:
        heading = frame[:, self.route_begin]
        lateral = frame[:, self.route_begin + 2]
        vx, vy, wz = frame[:, 42:45].unbind(-1)
        moving = (vx.abs() > .05).to(vx.dtype)
        blend = ((vx.abs() - .3) / .2).clamp(0., 1.)
        speed_scale = low_speed_scale + blend * (self.cruise_scale - low_speed_scale)
        if self.cadence_control:
            relief = self.terrain_blend(frame).squeeze(-1)
            # 平地仅微调正向慢速，0.5 m/s 巡航及更高速度完全不变。
            # 双源往返只复用 V6 的倒退补偿，旧单源控制器仍共用同一进度。
            forward_mix = getattr(self, "forward_pace_mix", self.pace_mix)
            scale = self.flat_scale - .03 * forward_mix * (vx > 0.) * (1. - blend)
            speed_scale = scale + relief * (speed_scale - scale)
        # 倒退时机身左侧对应路线右侧，世界偏航角的纠正方向不变。
        lateral_body = torch.where(vx < 0., -lateral, lateral) if self.reverse_course else lateral
        longitudinal = speed_scale * vx
        if self.reverse_course:
            # 仅补偿冻结基座的倒退欠速，奖励和速度统计始终使用原始指令。
            compensation = .14 - .06 * ((-vx - .20) / .10).clamp(0., 1.)
            if brake is not None:
                compensation = compensation * (1. - brake)
            longitudinal = longitudinal - (1. - .5 * self.pace_mix) * compensation * (-vx / .20).clamp(0., 1.)
        corrected = torch.stack((longitudinal, vy - moving * (.6 * lateral_body).clamp(-.25, .25),
                                 wz + moving * (1.3 * heading - .7 * lateral).clamp(-.8, .8)), -1)
        return torch.cat((frame[:, :42], corrected, frame[:, 45:]), -1)

    def corrected_base(self, frame: Tensor) -> Tensor:
        brake: Tensor | None = None
        if frame.ndim == 3:
            if self.pitch_brake:
                brake = self.reverse_brake(frame)
            frame = frame[:, -1]
        if self.v2_mix == 0.:
            return self.eth_base(frame)
        corrected = self.eth_base(self._route_frame(frame, 1., brake))
        if self.v2_mix == 1.:
            return corrected
        return (1. - self.v2_mix) * self.eth_base(frame) + self.v2_mix * corrected

    def residual_action(self, history: Tensor) -> Tensor:
        learned = torch.tanh(self.moe_action(history))
        if self.v2_mix == 1.:
            if self.cadence_control:
                learned = learned * self.residual_fraction(history)
            return self.residual_limit * learned
        # 只有原策略一侧需要旧的速度补偿和共享裁剪。凸组合的逐关节上界等于当前限幅。
        frame = self.framed(history)[:, -1]
        correction = self.eth_base(self._route_frame(frame, 1.12)) - self.eth_base(frame)
        old = (.4 * learned + self.route_feedback_gain * correction.clamp(-.4, .4)).clamp(-.4, .4)
        return (1. - self.v2_mix) * old + self.v2_mix * self.target_limit * learned
