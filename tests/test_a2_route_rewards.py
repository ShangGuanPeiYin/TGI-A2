# Copyright (c) 2026-2027 zh
"""内容：验证固定路线速度、横向纠偏梯度、往返势差和零航向。"""

import math
import unittest
from types import SimpleNamespace

import torch

from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import configure_eth_course, reward_terms, route_lateral_cost
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import POSE
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DIM


class TaskStub(SimpleNamespace):
    yaw = Go2ReferenceTaskModel.yaw
    tracking_velocity = Go2ReferenceTaskModel.tracking_velocity


class RouteRewardTests(unittest.TestCase):
    def setUp(self):
        cfg = config_for_robot("a2")
        cfg.experiment.eth_residual = cfg.experiment.route_tracking = True
        configure_eth_course(cfg)
        self.task = TaskStub(cfg=cfg, dt=.02, default_joint_pos=torch.zeros(12),
                             joint_limits=torch.tensor([[-3., 3.]] * 12), eth_base=lambda frame: frame[:, :12],
                             surface=SimpleNamespace(progress_goal=lambda origin: origin[:, 0]*0 + 2.))

    def pair(self, previous, following, yaw=0.):
        n = len(previous)
        state = TaskState(torch.zeros(n, 125), torch.zeros(n, 42), torch.tensor([[.5, 0., 0.]]*n),
                          torch.zeros(n, CONTEXT_DIM + 1))
        state.context[:, CONTEXT_DIM] = 5.
        state.physical[:, POSE.start + 1] = 5. + torch.tensor(previous)
        state.physical[:, 3] = -1.
        final = state.detached_clone()
        final.physical[:, POSE.start + 1] = 5. + torch.tensor(following)
        final.physical[:, POSE.stop - 1] = torch.as_tensor(yaw)
        return state, final

    def terms(self, before, after):
        n = before.physical.shape[0]
        return reward_terms(self.task, before, torch.zeros(n, 12), after, torch.zeros(n), torch.zeros(n, 45))

    def test_world_velocity_and_heading(self):
        before, after = self.pair([0., 0.], [0., 0.], [0., math.pi/2])
        after.physical[:, 4] = .5
        measured = self.task.tracking_velocity(after)
        torch.testing.assert_close(measured, torch.tensor([[.5, 0., 0.], [0., .5, 0.]]))
        t = self.terms(before, after)
        self.assertGreater(float(t["track_linear_velocity"][0]), float(t["track_linear_velocity"][1]))
        torch.testing.assert_close(t["route_heading"], torch.tensor([0., 1.]))

    def test_recovery_both_sides_and_round_trip(self):
        before, after = self.pair([4., 3.99, -4., -3.99, 4.], [3.99, 4., -3.99, -4., 4.])
        t = self.terms(before, after)
        recover = t["route_recovery"]
        self.assertGreater(float(recover[0]), 0.)
        self.assertLess(float(t["cross_track"][0]), float(t["cross_track"][1]))
        torch.testing.assert_close(recover[:2], recover[2:4])
        self.assertEqual(float(recover[:2].sum()), 0.)
        self.assertEqual(float(recover[-1]), 0.)
        # 远离后返回不产生净纠偏奖励，折扣下先受到的负奖励权重更大。
        self.assertLess(float(recover[1] + self.task.cfg.algo.gamma * recover[0]), 0.)

    def test_gradient_past_failure_threshold(self):
        offset = torch.tensor([-4., -.51, 0., .51, 4.], requires_grad=True)
        route_lateral_cost(offset).sum().backward()
        self.assertEqual(offset.grad.sign().tolist(), [-1., -1., 0., 1., 1.])
        self.assertGreater(float(offset.grad[-1]), .20)
