# Copyright (c) 2026-2027 zh
"""A2 运动/雷达双编码器与共享关节解码器。参考 Super Visual Mimic §3.3 式 (4)、(7)。"""

from copy import deepcopy

import torch
from torch import nn

from agents.supermimic.policy import Mlp
from ..go2_supermimic.mdp.reference_state import ANGULAR_BODY, CONTACT_FOUND


LATENT = 32
REFERENCE = (10, 33)
MAP = (3, 21, 15)


class PerceptivePolicy(nn.Module):
    """前 42 项为本体和上一拍完整动作，最后 3 项为当前指令。输出未缩放的 12 维动作。"""

    def __init__(self, spec, config):
        super().__init__()
        if (spec.observation_dim, spec.action_dim) != (45, 12):
            raise ValueError("Expected 45-D observation frames and 12 A2 joints")
        width = spec.history_length * 42
        self.terrain = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(), nn.Flatten(), nn.Linear(64 * 3 * 2, 128), nn.ELU(),
        )
        self.encoder = Mlp([width + 3 + 128, *config.actor_hidden, LATENT])
        self.decoder = Mlp([width + LATENT, *config.actor_hidden, 12])
        # 固定单位缩放，特权输入不会通过运行统计进入感知分支。
        self.register_buffer("scale", torch.tensor([.25] * 3 + [1.] * 15 + [.1] * 12 + [.25] * 12))

    def body(self, history):
        return (history[..., :42] * self.scale).flatten(1)

    def encode(self, history, terrain):
        x = torch.cat((self.body(history), history[:, -1, 42:45], self.terrain(terrain)), -1)
        return self.encoder(x).tanh()

    def decode(self, history, latent):
        # 动作缩放由环境统一处理，此处不再限幅至 ±0.25 rad。
        return self.decoder(torch.cat((latent, self.body(history)), -1))

    def forward(self, history, terrain):
        return self.decode(history, self.encode(history, terrain))


class VisualActor(nn.Module):
    """两条分支在共同的关节空间内学习，感知分支可以单独序列化。"""

    def __init__(self, spec, config):
        super().__init__()
        self.perception = PerceptivePolicy(spec, config)
        self.motion = Mlp([REFERENCE[0] * REFERENCE[1], *config.actor_hidden, LATENT])
        self.register_buffer("scale", torch.tensor([1.] * 12 + [.1] * 12 + [2.] * 3 + [1.] * 6))

    def policy_parameters(self):
        return self.parameters()

    @torch.no_grad()
    def initialize_pose(self, initial, default, scale):
        """只初始化可训练偏置，从各自然起点的平均关节目标附近开始。"""
        bias = ((initial - default) / scale).mean(0)
        self.perception.decoder.network[-1].bias.copy_(bias)
        return bias

    def encode_reference(self, reference):
        return self.motion((reference * self.scale).flatten(1)).tanh()

    def alignment(self, history, terrain, reference):
        # 同一个感知状态取参考。独立重算，防止对齐损失沿历史反传给解码器。
        with torch.no_grad():
            target = self.encode_reference(reference)
        feature = self.perception.encode(history.detach(), terrain.detach())
        return (feature - target).square().mean(-1)

    def forward(self, history, terrain, reference, visual):
        # 两支分别算特征，同一次解码只会使用对应分支的特征。
        motion = self.encode_reference(reference)
        sensor = self.perception.encode(history, terrain.detach())
        return self.perception.decode(history, torch.where(visual[:, None], sensor, motion))

    def inference(self):
        return deepcopy(self.perception).eval().requires_grad_(False)


def tracking_terms(task, state):
    """按动作完成后的参考帧计分。全部模仿项合计在每秒 [-0.2,0]，静止不能反复得正分。"""
    clip, frame = task.indices(state)
    bank = task.bank
    pose = bank.qpos[clip, frame]
    speed = bank.qvel[clip, frame]
    _, _, linear, _, joints, velocity = task.generalized_state(state)
    target = task.reference(state)[:, 0]
    # 参考姿态存相对旋转矩阵的前两列，避免小角度时 acos 梯度发散。
    rotation = target[:, 27:] - target.new_tensor([1., 0., 0., 0., 1., 0.])
    root = (target[:, 24:27] / .15).square().sum(-1) + (rotation / .40).square().sum(-1)
    joint = ((joints - pose[:, 7:]) / .35).square().mean(-1) + ((velocity - speed[:, 6:]) / 5.).square().mean(-1)
    twist = ((linear - speed[:, :3]) / .45).square().mean(-1)
    twist = twist + ((state.physical[:, ANGULAR_BODY] - speed[:, 3:6]) / 1.5).square().mean(-1)
    feet = ((task.local_feet(state) - bank.feet[clip, frame]) / .08).square().sum(-1)
    stance = bank.contact[clip, frame].to(feet.dtype)
    support = (state.physical[:, CONTACT_FOUND] - stance).square()
    dt = task.dt
    return {
        "imitate_root": .05 * dt * ((-root).exp() - 1.),
        "imitate_joints": .04 * dt * ((-joint).exp() - 1.),
        "imitate_twist": .04 * dt * ((-twist).exp() - 1.),
        "imitate_feet": .07 * dt * ((-feet - support).exp().mean(-1) - 1.),
    }
