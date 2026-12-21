# Copyright (c) 2026-2027 zh
"""内容：检查 V2 在真实与想象共用的转移上对跨阶、回退、停滞及动作代价的排序。"""

from types import SimpleNamespace
import unittest

import torch

from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot, configure_a2_v2
from src.tasks.locomotion.go2_supermimic.mdp import a2_course as course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2Surface, course_segments
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, FEET, POSE
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DIM, CONTEXT_ORIGIN


class StairRewardTests(unittest.TestCase):
    def setUp(self):
        cfg = config_for_robot("a2")
        cfg.experiment.eth_residual = cfg.experiment.route_tracking = True
        course.configure_eth_course(cfg)
        configure_a2_v2(cfg, 30000)
        surface = A2Surface.__new__(A2Surface)
        surface.map = SimpleNamespace(size=(18., 8.), rows=10, cols=4, plane=False)
        surface.slabs = course_segments(cfg.terrain, "cpu")
        actor = SimpleNamespace(residual_limit=torch.tensor([.72, 1.4, 1.6] * 4),
                                corrected_base=lambda frame: frame[:, :12])
        self.task = SimpleNamespace(
            cfg=cfg, dt=.02, surface=surface, v2_actor=actor, default_joint_pos=torch.zeros(12),
            joint_limits=torch.tensor([[-3., 3.]] * 12), tracking_velocity=lambda s: s.physical[:, 4:7],
            world_position=lambda s: torch.cat((s.physical[:, POSE][:, :2], s.physical[:, -1:]), -1))

    def frame(self, body_x, rear_x, clearance=.02, family=2):
        # 第 4 行为 8 cm 楼梯，前足在第一阶承重，后足摆动接近第一阶边缘。
        state = TaskState(torch.zeros(1, 130), torch.zeros(1, 42), torch.tensor([[.5, 0., 0.]]),
                          torch.zeros(1, CONTEXT_DIM + 1))
        y = (family - 1.5) * 8.
        state.context[:, CONTEXT_ORIGIN] = torch.tensor([-9., y, .48 if family == 3 else 0.])
        state.context[:, -1] = y
        state.physical[:, POSE] = torch.tensor([-9. + body_x, y, 0.])
        state.physical[:, -1] = .5
        state.physical[:, CONTACT_FOUND] = torch.tensor([1., 1., 0., 0.])
        feet = state.physical[:, FEET].view(4, 3)
        feet[:2, 0] = 1.16 - body_x
        feet[:2, 2] = (.40 if family == 3 else .08) + .032 - .5
        feet[2:, 0] = rear_x - body_x
        feet[2:, 2] = (.48 if family == 3 else .08) + clearance + .032 - .5
        return state

    def terms(self, before, after):
        return course.reward_terms(self.task, before, self.task.v2_actor.residual_limit[None],
                                   after, torch.zeros(1), torch.zeros(1, 45))

    def test_forward_clearance_ordering_and_gradients(self):
        for family in (2, 3):
            before = self.frame(1., .93, family=family)
            after = self.frame(1.01, .95, family=family)
            after.data.requires_grad_()
            terms = self.terms(before, after)
            low = self.terms(before, self.frame(1.01, .95, -.04, family))
            self.assertGreater(terms["stair_height_progress"].item(), 0.)
            self.assertGreater(terms["rear_edge_clearance"].item(), low["rear_edge_clearance"].item())
            self.assertAlmostEqual(terms["residual_magnitude"].item(), 1.)
            scales = course.course_reward_scales(self.task.cfg)
            self.assertEqual(terms.keys(), scales.keys())
            total = sum(scales[k] * terms[k] for k in terms)
            total.backward()
            self.assertTrue(torch.isfinite(after.data.grad).all())
            self.assertGreater(after.data.grad[0, FEET.start + 8].item(), 0.)
            self.assertGreater(after.data.grad[0, FEET.start + 6].item(), 0.)
            reverse = self.terms(after, before)
            for key in ("stair_height_progress", "rear_edge_clearance"):
                self.assertLessEqual((terms[key] + reverse[key]).item(), 1e-6)

    def test_no_idle_jump_or_flat_credit(self):
        for family in range(4):
            before = self.frame(1., .93, family=family)
            after = self.frame(1. if family >= 2 else 1.01, .95, family=family)
            after.physical[:, -1] += .12
            terms = self.terms(before, after)
            self.assertEqual(terms["stair_height_progress"].item(), 0.)
            self.assertEqual(terms["rear_edge_clearance"].item(), 0.)

    def test_goal_taper_and_pitch_dead_band(self):
        for x, expected in ((1.8, 1.), (1.925, .5), (2.01, 0.)):
            before, after = self.frame(x, .9, family=0), self.frame(x+.01, .9, family=0)
            after.physical[:, 1] = .2
            terms = self.terms(before, after)
            self.assertAlmostEqual(terms["command_progress"].item(), expected, places=4)
            self.assertEqual(terms["body_orientation_l2"].item(), 0.)
            after.physical[:, 2] = .2
            self.assertGreater(self.terms(before, after)["body_orientation_l2"].item(), 0.)
