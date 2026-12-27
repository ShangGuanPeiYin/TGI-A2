# Copyright (c) 2026-2027 zh
"""迁移 A2 部署策略和 TGI 冲量模型，分别保留来源、动作控制与落点预测。"""

from pathlib import Path

import torch

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import MoeActor
from ..go2_supermimic.mdp.a2_perception import observation_semantics
from ..go2_supermimic.rl.deployment import checkpoint_actor
from ..go2_supermimic.rl.eth_policy import EthBase, EthRouteActor
from . import TASK_ID

ASCENT_ANCHOR = dict(origin="v5_actor", student_fraction=.10, full_speed=.10,
                     relief_start=.02, relief_end=.07)


class RoundTripActor(EthRouteActor):
    """沿用 V6 的动作、路线反馈和制动。放宽幅度只由策略可见的高差决定。"""

    def __init__(self, spec, config, source, *, legacy=False):
        if (spec.observation_dim, spec.history_length, spec.action_dim) != (259, 5, 12):
            raise ValueError("Expected five 259-D V6 frames and twelve A2 actions")
        super().__init__(spec, config, EthBase(), 0.)
        self.set_v2_progress(1000, v3=True)
        self.set_cadence_control(True, True)
        self.reverse_course = self.pitch_brake = True
        self.reverse_residual = source["reverse_residual"]
        self.reverse_relief_extra = source["reverse_relief_extra"]
        self.pace_mix = source["pace_mix"]
        # 旧版 v3 只存一个 pace_mix，正向和倒退共用。
        if "dynamics" in source:
            self.forward_pace_mix = source["forward_pace_mix"]
        self.legacy = legacy
        self.ascent_anchor = None
        if "ascent_anchor" in source:
            self.enable_anchor(spec, config)
        self.set_progress(0)

    def enable_anchor(self, spec, config):
        """只克隆 MoE、输出头和两套统计，不复制 ETH、路线反馈或落点预测。"""
        self.relief_start = ASCENT_ANCHOR["relief_start"]
        self.relief_end = ASCENT_ANCHOR["relief_end"]
        with torch.random.fork_rng(devices=[]):
            anchor = MoeActor(spec, config)
        weights = self.state_dict()
        anchor.load_state_dict({k: weights[k] for k in anchor.state_dict()})
        self.ascent_anchor = anchor.eval().requires_grad_(False)

    def residual_action(self, history):
        if self.ascent_anchor is None:
            return super().residual_action(history)
        frames = self.framed(history)
        speed = (frames[:, -1, 42:43] / ASCENT_ANCHOR["full_speed"]).clamp(0., 1.)
        gate = speed * self.terrain_blend(frames).amax(1)
        learned = torch.tanh(self.moe_action(history))
        # 冻结教师参数，保留想象时经历史输入反传的路径梯度。
        reference = torch.tanh(self.ascent_anchor(history))
        mixed = torch.lerp(learned, reference, (1. - ASCENT_ANCHOR["student_fraction"]) * gate)
        return self.residual_limit * (mixed * self.residual_fraction(history))

    def set_progress(self, updates):
        # 以成功的策略更新数计时，预热及跳过的更新均不改变部署行为。
        phase = min(1., updates / (1500. if self.legacy else 500.))
        self.mix = phase * phase * (3. - 2. * phase)

    def residual_fraction(self, history):
        if self.mix == 0.:
            return super().residual_fraction(history)
        frames = self.framed(history)
        # 沿用 2–7 cm 高差、俯仰角与盲区保护，平地保持 6% 低干扰边界。
        width = self.patch_width
        valid = frames[..., -(width + 1):-1] > .5
        z = frames[..., -(2 * width + 1):-(width + 1)]
        spread = z.masked_fill(~valid, -1.5).amax(-1) - z.masked_fill(~valid, 1.5).amin(-1)
        if self.legacy:
            # SoftLeg 之前的 v3 没有盲区和俯仰放宽，不能按新限幅解释旧权重。
            blend = ((spread.amax(1, keepdim=True) - .05) / .05).clamp(0., 1.)
        else:
            relief = ((spread - self.relief_start) / (self.relief_end - self.relief_start)).clamp(0., 1.)
            tilt = ((frames[..., 3:4].abs() - .14) / .06).clamp(0., 1.)
            blend = torch.maximum(relief.unsqueeze(-1), tilt).amax(1)
            blind = valid.sum(-1).amax(1, keepdim=True) < 2
            blend = torch.where(blind, 1., blend)
        flat = self.flat_fraction
        forward = flat + (1. - flat) * blend
        reverse = flat * self.reverse_residual
        reverse = reverse + (.65 - reverse) * blend
        target = torch.where(frames[:, -1, 42:43] < 0., reverse, forward)
        if self.mix == 1.:
            return target
        return torch.lerp(super().residual_fraction(history), target, self.mix)

    def bounded_action(self, history, action, noise):
        """实采和想象共用动作边界，噪声在残差缩放前给出。"""
        base = self.corrected_base(history)
        fraction = self.residual_fraction(history)
        limit = self.residual_limit * fraction
        raw = action + noise * fraction.detach()
        return raw.clamp(min=base-limit, max=base+limit), raw, fraction.detach()


def _origin(data, path, *, tgi):
    old = data["spec"]
    flags = ("a2_v3", "a2_v4", "a2_v5", "a2_v5_full")
    if (not all(data.get(key) for key in flags) or ("tgi" in data) != tgi or ("a2_v6" in data) != tgi
            or old["semantic_id"] != observation_semantics(True) or old["privileged_dim"] != (267 if tgi else 265)
            or (old["observation_dim"], old["history_length"], old["action_dim"]) != (259, 5, 12)
            or not data["world_model"]["foothold_predictor.ready"]):
        raise ValueError("Expected a V6 TGI checkpoint" if tgi else "Expected a full V5 deployment checkpoint")
    if tgi and (not data["a2_v6"] or not data.get("reverse_pitch_brake")
                or "pace_mix" not in data or "reverse_residual" not in data):
        raise ValueError("Missing V6 reverse controls")
    return dict(path=str(Path(path).resolve()), iteration=data["iteration"], semantic_id=old["semantic_id"])


def historical_actor(data, path, spec, config, *, dynamics=None, dynamics_path=None):
    """单源沿用 V6 部署 EMA。双源仅从 V5 装配部署策略，V6 提供倒退控制参数。"""
    if (dynamics is None) != (dynamics_path is None):
        raise ValueError("Specify both the dynamics checkpoint and its path")
    source = _origin(data, path, tgi=dynamics is None)
    if dynamics is None:
        controls = data
        source.update(actor_origin="v6_tgi_ema", ema_origin="v6_tgi_ema")
    else:
        controls = dynamics
        source.update(dynamics=_origin(dynamics, dynamics_path, tgi=True),
                      actor_origin="v5_actor", ema_origin="v5_actor_clone")
    # 原通用部署器依靠这两个键选择网络。缺失时不能误选直接策略或无路线的 ETH。
    for key in ("eth_base.mlp.0.weight", "route_feedback_gain"):
        if key not in data["actor"]:
            raise RuntimeError(f"Missing key for ETH route policy: {key}")
    deployed, _ = checkpoint_actor(data)
    if (not isinstance(deployed, EthRouteActor) or not deployed.cadence_control or not deployed.v5_full
            or deployed.v2_mix != 1.):
        raise ValueError("Expected a trained ETH route residual controller")
    # 早期 V6 尚无可见高差额外倍率，按原部署约定取零。
    source.update(reverse_residual=controls["reverse_residual"], reverse_relief_extra=controls.get("reverse_relief_extra", 0.),
                  pace_mix=controls["pace_mix"], forward_pace_mix=deployed.pace_mix)
    actor = RoundTripActor(spec, config, source)
    actor.load_state_dict(deployed.state_dict(), strict=True)
    return actor, source


def transfer_world_model(model, data, dynamics):
    """落点头归策略所有。先完全去掉辅助源的同名参数，防止缺失项被静默补齐。"""
    weights = data["world_model"]
    if dynamics is not None:
        prefix = "foothold_predictor."
        impulse = {k: v for k, v in dynamics["world_model"].items() if not k.startswith(prefix)}
        weights = impulse | {k: v for k, v in weights.items() if k.startswith(prefix)}
    model.load_state_dict(weights, strict=True)


@torch.no_grad()
def migrate_critic(critic, old):
    """保留意义相同的列及隐藏层。新路线特征初始零权重，新奖励从零价值校准。"""
    # 扣除旧状态的三列质心角动量、指令计时器以及旧课程专用特征。
    # 新顺序为物理 119、上次动作 12、命令 3、地形 77、仿真上下文 16。
    columns = [*range(119), *range(122, 137), *range(138, 231)]
    target = critic.state_dict()
    first = "net.network.0.weight"
    target[first].zero_()
    for key in (first, "normalizer.mean", "normalizer.var"):
        target[key][..., :len(columns)].copy_(old[key][..., columns])
    # 原有五亿余次价值统计对新增时钟和里程没有意义。
    target["normalizer.count"].copy_(old["normalizer.count"].clamp_max(2**16))
    output = f"net.network.{len(critic.net.network)-1}."
    for key, tensor in target.items():
        if key.startswith(output):
            tensor.zero_()
        elif key.startswith("net.") and key != first:
            tensor.copy_(old[key])


def validate_checkpoint(data):
    if (data.get("task"), data.get("algorithm")) != (TASK_ID, "supermimic_tgi") or data.get("version") not in (3, 4):
        raise ValueError("Expected a version 3 or 4 ETH round-trip checkpoint")
    source = data["source"]
    # 原单源 v3 没有这四个字段，不能把不完整的双源快照识别成旧版。
    if source.keys() & {"actor_origin", "ema_origin", "dynamics", "forward_pace_mix"}:
        roles = source.get("actor_origin"), source.get("ema_origin")
        if roles == ("v5_actor", "v5_actor_clone"):
            if (not {"path", "iteration", "semantic_id"} <= source.get("dynamics", {}).keys()
                    or source.get("forward_pace_mix") != 0.):
                raise ValueError("Incomplete V5 transfer provenance or forward control")
        elif (roles != ("v6_tgi_ema", "v6_tgi_ema") or "dynamics" in source
              or source.get("forward_pace_mix") != source["pace_mix"]):
            raise ValueError("Invalid V6 transfer provenance or forward control")
    if data["version"] == 4:
        if (source.get("actor_origin") != "v5_actor" or source.get("ascent_anchor") != ASCENT_ANCHOR
                or any(not src.get("path") or src.get("iteration", 0) <= 0
                       or src.get("semantic_id") != observation_semantics(True)
                       for src in (source, source["dynamics"]))):
            raise ValueError("Invalid V4 ascent anchor provenance")
        if data.get("evaluation_only") is True:
            if ("converted_from" not in data or data.keys() & {"learner", "guard", "rollout"}
                    or not 0 <= data["residual_updates"] <= data["iteration"]):
                raise ValueError("Invalid evaluation-only checkpoint")
            return
        if "policy" in data["guard"]:
            guard = data["guard"]
            saved = guard["policy"]["actor"]
            frozen = {k for k in data["actor"] if k.startswith("ascent_anchor.")}
            if (guard["ema"].keys() != data["ema"].keys() or saved.keys() != data["actor"].keys()
                    or any(not torch.equal(saved[k], data["actor"][k]) for k in frozen)):
                raise ValueError("Inconsistent V4 rollback anchor or EMA")
    elif "ascent_anchor" in source or "evaluation_only" in data:
        raise ValueError("Unexpected V4 metadata in V3 checkpoint")
    updates = data["learner"]["actor_updates"]
    if not 0 <= data["residual_updates"] <= updates:
        raise ValueError("Invalid residual schedule")
    if "policy" in data["guard"] and not 0 <= data["guard"]["residual_updates"] <= updates:
        raise ValueError("Invalid guard residual schedule")


def evaluation_actor(data, device):
    """按版本独立构造 EMA 部署策略，不依赖历史源文件。"""
    validate_checkpoint(data)
    legacy = data["version"] == 3 and "training" not in data["rollout"]
    actor = RoundTripActor(AlgorithmSpec(**data["spec"]), SuperMimicConfig(**data["config"]), data["source"],
                           legacy=legacy)
    if set(data["ema"]) != {name for name, p in actor.named_parameters() if p.requires_grad}:
        raise ValueError("Incomplete EMA parameters")
    actor.load_state_dict({**data["actor"], **data["ema"]}, strict=True)
    actor.set_progress(data["residual_updates"])
    return actor.eval().requires_grad_(False).to(device)


def repair_ascent(checkpoint, source):
    """旧 SoftLeg 部署保留原 EMA，显式从相同 V5 提取冻结参考。禁止恢复旧优化器或物理状态。"""
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_checkpoint(data)
    origin = data["source"]
    if data["version"] != 3 or origin.get("actor_origin") != "v5_actor" or "training" not in data["rollout"]:
        raise ValueError("Expected a dual-source SoftLeg V3 checkpoint")
    v5 = torch.load(source, map_location="cpu", weights_only=True)
    if _origin(v5, source, tgi=False) != {k: origin[k] for k in ("path", "iteration", "semantic_id")}:
        raise ValueError("Expected the original V5 source")
    reference, _ = checkpoint_actor(v5)
    actor = evaluation_actor(data, "cpu")
    if not isinstance(reference, EthRouteActor) or not reference.v5_full or not all(
            torch.equal(w, reference.eth_base.state_dict()[k]) for k, w in actor.eth_base.state_dict().items()):
        raise ValueError("Expected matching V5 ETH base")
    keys = ("task", "algorithm", "spec", "config", "seed", "iteration", "steps", "residual_updates", "ema", "predictor")
    result = {k: data[k] for k in keys}
    result.update(version=4, source=dict(origin, ascent_anchor=ASCENT_ANCHOR.copy()),
                  converted_from=str(Path(checkpoint).resolve()), evaluation_only=True)
    actor.enable_anchor(AlgorithmSpec(**data["spec"]), SuperMimicConfig(**data["config"]))
    anchor = actor.ascent_anchor
    anchor.load_state_dict({k: v5["actor"][k] for k in anchor.state_dict()})
    result["actor"] = actor.state_dict()
    evaluation_actor(result, "cpu")
    return result
