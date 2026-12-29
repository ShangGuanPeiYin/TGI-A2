# Copyright (c) 2026-2027 zh
"""关节位置转 PD 力矩，按 MPC 执行端的两拍传输延迟和一阶响应逐拍推进。"""

from dataclasses import dataclass
from math import expm1

import torch
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg
from mjlab.utils.spec_config import CollisionCfg

from ..go2_supermimic.mdp.state_spec import JOINT_NAMES

DT = .002
SUBSTEPS = 10
ALPHA = -expm1(-DT/.005)


def tick(queue, demand):
    first, second, output = queue.unbind(1)
    return torch.stack((second, demand, output+ALPHA*(first-output)), 1)


@dataclass(kw_only=True)
class MotorCfg(IdealPdActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return Motor(self, entity, target_ids, target_names)


class Motor(IdealPdActuator):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.queue = self.stiffness.new_zeros((data.nworld, 3, len(self.target_ids)))

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.queue[env_ids] = 0.

    def compute(self, cmd):
        self.queue.copy_(tick(self.queue, super().compute(cmd)))
        return self.queue[:, 2]


def configure(native, cfg):
    robot = native.scene.entities["robot"]
    robot.articulation.actuators = tuple(
        MotorCfg(target_names_expr=(f".*_{joint}_joint",), stiffness=cfg.control.stiffness[joint],
                 damping=cfg.control.damping[joint], effort_limit=cfg.control.effort_limit[joint],
                 armature=cfg.control.armature[joint])
        for joint in ("hip", "thigh", "calf"))
    robot.collisions = (CollisionCfg(geom_names_expr=(".*_collision",), condim=3, priority=1,
                                     friction=(.6, .005, .0001), contype=1, conaffinity=0),)


def read_motors(robot):
    queue = robot.data.joint_pos.new_empty((len(robot.data.joint_pos), 3, len(JOINT_NAMES)))
    for actuator in robot.actuators:
        queue[:, :, actuator.target_ids] = actuator.queue
    return queue.flatten(1)


def restore_motors(robot, memory):
    for actuator in robot.actuators:
        actuator.queue.copy_(memory.view(-1, 3, 12)[:, :, actuator.target_ids])


def predict(queue, target, geometry, previous, current):
    """模型以整拍预测关节状态。插值首尾状态近似子步轨迹，显式保留两拍指令队列。"""
    q, qd = previous[-2:]
    q1, qd1 = current[-2:]
    queue = queue.reshape(-1, 3, 12)
    for k in range(SUBSTEPS):
        pos = torch.lerp(q, q1, k/SUBSTEPS)
        vel = torch.lerp(qd, qd1, k/SUBSTEPS)
        force = geometry.kp*(target-pos)-geometry.kd*vel
        queue = tick(queue, force.clamp(-geometry.limit, geometry.limit))
    return queue.flatten(1)
