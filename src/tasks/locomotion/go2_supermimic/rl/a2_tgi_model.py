# Copyright (c) 2026-2027 zh
"""A2 的 TGI 转移和开环监督，依据 ETH Zurich TGI 7dc5dbe training/trainer.py 的 wm_loss。"""

import torch
from torch.nn import functional as F

from agents.supermimic.interfaces import TaskState
from agents.supermimic.tgi import ImpulseWorldModel, yaw_mat
from agents.supermimic.world_model import WorldModel
from ..mdp.reference_state import CONTACT_FOUND, FOOT_CONTACT_FORCE, LEG_CONTACT_FORCE
from ..mdp.state_spec import CONTEXT_ENCODER_BIAS, CONTEXT_DYNAMICS, CONTEXT_FRICTION, PREVIOUS_ACTION
from .world_model import Go2WorldModel


class A2ImpulseModel(ImpulseWorldModel):
    # 每足末子步修正触地、法向和二维摩擦，另预测全拍非足碰撞峰值。
    contact_width = 4 * 4 + 1
    configure_supervised_compile = WorldModel.configure_supervised_compile
    loss = WorldModel.loss
    fpm_metrics = Go2WorldModel.fpm_metrics

    def __init__(self, task, hidden):
        geometry = task.tgi_geometry
        super().__init__(geometry.terrain_dim, 4 + CONTEXT_DYNAMICS.stop - CONTEXT_DYNAMICS.start, hidden, geometry.mask,
                         auxiliary=self.contact_width)
        self.task, self.geometry = task, geometry
        self.foothold_predictor = task.foothold_predictor
        self.register_buffer("last_fpm_count", torch.zeros((), dtype=torch.int64), persistent=False)
        self.register_buffer("last_fpm_error", torch.zeros(()), persistent=False)
        self.register_buffer("floor", torch.tensor(
            [3e-3] * 3 + [5e-3] * 3 + [2e-2] * 3 + [5e-2] * 3 + [3e-3] * 12 + [5e-2] * 12))
        self.register_buffer("last_errors", torch.zeros(6), persistent=False)
        self._compiled_supervised = None

    def migrate_checkpoint(self, data):
        """扩展旧 TGI 输出层，原有行和 Adam 历史不变，新行从零残差开始。"""
        weights = data["world_model"]
        prefix = f"net.{len(self.net) - 1}."
        if weights[prefix + "bias"].shape == self.net[-1].bias.shape:
            return
        optimizer = data["learner"]["model"]
        # 仅中间线性层矩阵用 Muon，首尾层仍在单个 Adam 参数组内。
        excluded = set()
        if "muon" in optimizer:
            optimizer = optimizer["adam"]
            excluded = {layer.weight for layer in self.net[1:-1] if isinstance(layer, torch.nn.Linear)}
        names = [name for name, param in self.net.named_parameters(prefix="net") if param not in excluded]
        for key in (prefix + "weight", prefix + "bias"):
            old = weights[key]
            if old.shape != (self.motion_width, *self.state_dict()[key].shape[1:]):
                raise ValueError(f"Invalid TGI output shape for {key}: {old.shape}")
            param_id = optimizer["param_groups"][0]["params"][names.index(key)]
            moments = optimizer["state"].get(param_id, {})
            for storage, name in [(weights, key)] + [(moments, k) for k in moments if k != "step"]:
                tensor = storage[name]
                if tensor.shape != old.shape:
                    raise ValueError(f"Invalid TGI optimizer shape for {key}: {tensor.shape}")
                zeros = tensor.new_zeros(self.contact_width, *tensor.shape[1:])
                storage[name] = torch.cat((tensor, zeros))

    def _inputs(self, state, S, action):
        context = state.context
        xi = torch.cat((context[:, :1], context[:, 13:16], context[:, CONTEXT_DYNAMICS]), -1)
        offset = self.task.default_joint_pos - context[:, CONTEXT_ENCODER_BIAS]
        K = self.geometry.context(state, S)
        # A2 仅足端设置高优先级随机滑动摩擦，非足接触保持默认摩擦锥。
        mu = context[:, CONTEXT_FRICTION, None].expand(-1, 4)
        K["geo"]["mu"] = torch.cat((mu, mu.new_full((len(mu), self.nb - 4), getattr(self.task, "body_friction", self.MU))), -1).unsqueeze(-1)
        return S, K["tf"], offset + self.geometry.scale * action, offset + self.geometry.scale * state.memory[:, PREVIOUS_ACTION], xi, K["geo"]

    @torch.no_grad()
    def prepare_statistics(self, state, action, target, mask=None):
        S = self.geometry.state(state)
        inputs = self.inputs(*self._inputs(state, S, action)[:-1])
        labels = self.targets(S, self.geometry.state(target))
        return self.in_norm.prepare_update(inputs, mask), self.out_norm.prepare_update(labels, mask)

    @torch.no_grad()
    def apply_statistics(self, statistics):
        for norm, stats in zip((self.in_norm, self.out_norm), statistics):
            # 有效历史样本数封顶，不在旧课程到达上限后冻结高阶数据。
            norm.count.clamp_max_(2e8)
            norm.apply_update(stats)
            norm.count.clamp_max_(2e8)

    def _contact_step(self, S, tf, a, a_prev, xi, geo):
        S1, logits, forces, load, contact, residual = self._impulse_step(S, tf, a, a_prev, xi, geo)
        # 动力学使用整拍平均力。支撑计时和落足事件使用末子步，碰腿用整拍峰值。
        correction = residual[:, :16].reshape(-1, 4, 4)
        end_logits = logits + correction[..., 0]
        end = contact[:, :4, 1:] + correction[..., 1:]
        normal = torch.sigmoid(end_logits) * F.softplus(end[..., 0]) * self.F0
        end_force = self._force(yaw_mat(S[1]), geo["n"][:, :4], normal, end[..., 1:], geo["mu"][:, :4])
        leg_peak = forces[:, 4:12].norm(dim=-1).amax(-1, keepdim=True) + self.F0 * residual[:, -1:]
        return S1, forces, load, end_logits, end_force, leg_peak

    def transition(self, state, action):
        S = self.geometry.state(state)
        S1, forces, _, logits, end_force, peak = self._contact_step(*self._inputs(state, S, action))
        if hasattr(self.geometry, "possible_leg_contact"):
            # 仅新双分支想象过滤悬空时的低幅假峰；冲量、强冲击、真实标签和硬阈值不变。
            possible = self.geometry.possible_leg_contact(S, S1)
            peak = torch.where(possible[:, None] | (peak >= self.F0), peak, 0.)
        physical = self.geometry.physical(state, action, S1, end_force, logits.sigmoid(), leg_peak=peak.clamp_min(0.))
        predicted = self.task.advance(state, action, physical)
        predicted.context[:, -39:] = forces.flatten(1)
        return predicted, self.geometry.unsupported(S1), self.geometry.base_clearance(S1)

    def _loss(self, window):
        state = window.initial
        S = self.geometry.state(state)
        std = torch.maximum(self.out_norm.std(), self.floor)
        errors, force_errors, classification = [], [], []
        end_forces, end_contacts, peaks = [], [], []
        for step, action in enumerate(window.actions.unbind(1)):
            # 只读取外生参数、前一动作和标签，几何全程来自模型预测。
            previous = S
            S, forces, load, logits, end_force, peak = self._contact_step(*self._inputs(state, S, action))
            target = window.targets.index((slice(None), step))
            if hasattr(self.task, "motor_slot"):
                # 延迟电机属于内生状态，开环多步预测不能读取下一拍的真值电机队列。
                slot = self.task.motor_slot
                memory = target.memory.clone()
                memory[:, slot] = self.task.motor_step(state.memory[:, slot], action, previous, S)
                state = TaskState(target.physical, memory, target.command, target.context)
            else:
                state = target
            label = state.context[:, -39:].reshape(-1, 13, 3)
            errors.append((self.state_error(S, self.geometry.state(state)) / std).square().mean(-1))
            force_errors.append(((forces - label) / self.F0).square().sum(-1).mean(-1))
            classification.append(F.binary_cross_entropy(
                load.clamp(1e-5, 1 - 1e-5), (label.norm(dim=-1) > 1.).float(), reduction="none").mean(-1))
            # 传感器方向为机器人对地面的力，与模型力相反。
            force_error = (end_force + state.physical[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)) / self.F0
            end_forces.append(force_error.square().sum(-1).mean(-1))
            end_contacts.append(F.binary_cross_entropy_with_logits(
                logits, state.physical[:, CONTACT_FOUND], reduction="none").mean(-1))
            peaks.append(((peak - state.physical[:, LEG_CONTACT_FORCE]) / self.F0).square().squeeze(-1))
        losses = torch.stack([torch.stack(values, 1) for values in
                              (errors, force_errors, classification, end_forces, end_contacts, peaks)])
        summed = (losses * window.valid).sum((1, 2))
        self.last_errors.add_(summed.detach() / window.valid.sum().clamp_min(1))
        # 新监督按四足和一个腿部峰值分摊力项，原动力学及冲量项保持原尺度。
        end_loss = (4 * summed[3] + summed[5]) / 5 + summed[4]
        return (summed[0] + .5 * (summed[1] + summed[2]) + .25 * end_loss) / window.actions.shape[0]
