# Copyright (c) 2026-2027 zh
"""检查 V4 同速短步与平稳动作排序、连续板缘和想象接触梯度。"""

from types import SimpleNamespace
import unittest

import torch

from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.config.robots import (
    config_for_robot, configure_a2_v2, configure_a2_v3, configure_a2_v4, configure_a2_v5, configure_a2_v6,
)
from src.tasks.locomotion.go2_supermimic.mdp import a2_course as course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2Surface, course_segments
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
    CONTACT_FOUND, FEET, FOOT_CONTACT_FORCE, FOOT_VELOCITY_XY, JOINT_VELOCITY, POSE, VELOCITY_HEADING,
)
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import (
    AIR_TIME, CONTACT, CONTACT_TIME, CONTEXT_DIM, CONTEXT_ORIGIN, MEMORY_DIM, PREVIOUS_ACTION, PREVIOUS_PREVIOUS_ACTION,
)


class V4RewardTests(unittest.TestCase):
    def setUp(self):
        cfg = config_for_robot("a2")
        cfg.experiment.eth_residual = cfg.experiment.route_tracking = True
        course.configure_eth_course(cfg)
        configure_a2_v2(cfg, 30000)
        configure_a2_v3(cfg, 60000)
        configure_a2_v4(cfg, 85000)
        surface = A2Surface.__new__(A2Surface)
        surface.map = SimpleNamespace(size=cfg.terrain.patch_size_m, rows=cfg.terrain.core_rows, cols=4, plane=False)
        surface.slabs = course_segments(cfg.terrain, "cpu")
        self.task = SimpleNamespace(
            cfg=cfg, dt=.02, surface=surface, default_joint_pos=torch.zeros(12), joint_limits=torch.tensor([[-3., 3.]] * 12),
            v2_actor=SimpleNamespace(residual_limit=torch.ones(12), corrected_base=lambda frame: frame),
            tracking_velocity=lambda s: s.physical[:, VELOCITY_HEADING],
            world_position=lambda s: torch.cat((s.physical[:, POSE][:, :2], s.physical[:, -1:]), -1))

    def frame(self, x, foot_x, sole=.24, family=2):
        # 第四行 20 cm 双段路线。第一块踏板前缘在 0.95 m。
        s = TaskState(torch.zeros(1, 130), torch.zeros(1, MEMORY_DIM), torch.tensor([[.5, 0., 0.]]),
                      torch.zeros(1, CONTEXT_DIM + 1))
        y = (family - 1.5) * 8.
        s.context[:, CONTEXT_ORIGIN] = torch.tensor([-12., y, 1.2 if family == 3 else 0.])
        s.context[:, -1] = y
        s.physical[:, POSE] = torch.tensor([-12. + x, y, 0.])
        s.physical[:, VELOCITY_HEADING.start] = .5
        s.physical[:, CONTACT_FOUND.start + 1] = 1.
        s.physical[:, FOOT_CONTACT_FORCE].view(4, 3)[1, 2] = -50.
        s.physical[:, -1] = .5
        feet = s.physical[:, FEET].view(4, 3)
        feet[:, 0] = foot_x - x
        feet[:, 2] = sole + .032 - .5
        return s

    def terms(self, before, after, action=None):
        return course.reward_terms(self.task, before, torch.zeros(1, 12) if action is None else action,
                                   after, torch.zeros(1), torch.zeros(1, 12))

    def test_short_swing_and_action_reversal(self):
        before, after = self.frame(.8, .9, family=0), self.frame(.81, .91, family=0)
        before.memory[:, AIR_TIME] = .06
        after.memory[:, CONTACT] = 1.
        before.memory[:, PREVIOUS_ACTION] = .5
        short = self.terms(before, after)
        self.assertEqual(short.keys(), course.course_reward_scales(self.task.cfg).keys())
        self.assertAlmostEqual(short["short_swing"].item(), 1. - .06 / .14, places=6)
        self.assertGreater(short["smoothness"].item(), .7)
        before.memory[:, AIR_TIME] = .18
        before.memory[:, PREVIOUS_PREVIOUS_ACTION] = 1.
        steady = self.terms(before, after)
        for key in ("short_swing", "smoothness", "front_edge_clearance", "under_tread"):
            self.assertEqual(steady[key].item(), 0.)
        self.assertGreater(sum(w * (steady[k] - short[k]) for k, w in course.V4_REWARD_SCALES.items()).item(), 0.)

    def test_conditional_air_time_and_gradients(self):
        before, after = self.frame(.8, .9), self.frame(.81, .91)
        before.memory[:, AIR_TIME] = .03
        before.memory[:, CONTACT] = .5
        after.memory[:, CONTACT] = .5
        self.assertEqual(self.terms(before, after)["short_swing"].item(), 0.)
        after.memory[:, CONTACT] = .8
        after.physical[:, CONTACT_FOUND] = 1.
        after.physical[:, FOOT_CONTACT_FORCE].view(4, 3)[:, 2] = -50.
        after.physical[:, FOOT_VELOCITY_XY] = .3
        after.data.requires_grad_()
        action = torch.full((1, 12), .2, requires_grad=True)
        terms = self.terms(before, after, action)
        self.assertAlmostEqual(terms["short_swing"].item(), .5 * .3 * (1. - .06 / .14), places=6)
        (terms["short_swing"] + terms["smoothness"] + terms["foot_slip"]).sum().backward()
        self.assertTrue(torch.isfinite(after.data.grad).all())
        self.assertTrue((after.data.grad[:, 130 + CONTACT.start:130 + CONTACT.stop] > 0.).all())
        self.assertTrue((after.data.grad[:, FOOT_VELOCITY_XY] > 0.).all())
        self.assertTrue((action.grad > 0.).all())

    def test_front_clearance_and_under_tread(self):
        before, after = self.frame(.85, .94), self.frame(.86, .96)
        low = self.terms(before, self.frame(.86, .96, .11))
        after.data.requires_grad_()
        high = self.terms(before, after)
        self.assertGreater(high["front_edge_clearance"].item(), low["front_edge_clearance"].item())
        self.assertLess(high["under_tread"].item(), low["under_tread"].item())
        (high["front_edge_clearance"] - high["under_tread"]).sum().backward()
        self.assertTrue(torch.isfinite(after.data.grad).all())
        self.assertGreater(after.data.grad[0, FEET.start + 2].item(), 0.)

    def test_rapid_retreat_offsets_slow_crossings(self):
        frames = [self.frame(.9 + i * .01, .90 + i * .01, .30) for i in range(11)]
        outward = self.terms(frames[0], frames[-1])
        self.assertEqual(outward["front_edge_clearance"].item(), .5)
        for s in frames:
            s.physical[:, FEET].view(4, 3)[1] = torch.tensor([1.05 - (s.physical[0, POSE.start] + 12.), 0., -.268])
        steps = [self.terms(a, b) for a, b in zip(frames, frames[1:] + frames[:1], strict=True)]
        for key in ("stair_height_progress", "front_edge_clearance", "rear_edge_clearance"):
            self.assertGreater(sum(s[key].item() for s in steps[:-1]), 0.)
            self.assertLessEqual(sum(s[key].item() for s in steps), 1e-5)

    def test_no_airborne_edge_credit_or_normal_support_penalty(self):
        before, after = self.frame(.85, .94), self.frame(.86, .96, .20)
        walk = self.terms(before, after)
        self.assertGreater(walk["front_edge_clearance"].item(), 0.)
        self.assertAlmostEqual(walk["under_tread"].item(), 0., places=7)
        after.physical[:, CONTACT_FOUND] = 0.
        jump = self.terms(before, after)
        for key in ("front_edge_clearance", "rear_edge_clearance", "stair_height_progress"):
            self.assertEqual(jump[key].item(), 0.)

    def test_progress_closed_loops_before_and_across_goal(self):
        for start in (1., 1.86):
            frames = [self.frame(start + i * .01, .94, family=0) for i in range(17)]
            values = [self.terms(a, b)["command_progress"].item()
                      for a, b in zip(frames, frames[1:] + frames[:1], strict=True)]
            self.assertGreater(sum(values[:-1]), 0.)
            self.assertLessEqual(sum(values), 1e-5)

    def test_descent_risk(self):
        before, after = self.frame(.9, .94, 1.25, 3), self.frame(.91, .96, 1.25, 3)
        walk = self.terms(before, after)
        self.assertEqual(walk["descent_overspeed"].item(), 0.)
        after.physical[:, VELOCITY_HEADING] = torch.tensor([1.5, 0., -1.5])
        rush = self.terms(before, after)
        self.assertGreater(rush["descent_overspeed"].item(), .8)
        for k in ("command_progress", "front_edge_clearance", "rear_edge_clearance"):
            self.assertLess(rush[k].item(), walk[k].item())

    def test_default_drop_speed_preserved_across_migrations(self):
        cfg = self.task.cfg
        self.assertEqual(cfg.reward.descent_drop_speed, .85)
        configure_a2_v5(cfg, 110000)
        self.assertEqual(cfg.reward.descent_drop_speed, .85)
        configure_a2_v6(cfg, 135000)
        self.assertEqual(cfg.reward.descent_drop_speed, .85)

    def test_v5_drop_speed_boundary(self):
        configure_a2_v5(self.task.cfg, 110000)
        before, after = self.frame(.9, .94, 1.25, 3), self.frame(.91, .96, 1.25, 3)
        for limit in (.85, .75):
            self.task.cfg.reward.descent_drop_speed = limit
            for speed in (limit - .05, limit, limit + .05):
                with self.subTest(limit=limit, speed=speed):
                    after.physical[:, VELOCITY_HEADING.stop - 1] = -speed
                    risk = self.terms(before, after)["descent_overspeed"].item()
                    expected = .05**2 / (.05**2 + .4**2) if speed > limit else 0.
                    self.assertAlmostEqual(risk, expected, places=6)

    def test_v5_short_support_and_swing(self):
        configure_a2_v5(self.task.cfg, 110000)
        before, after = self.frame(.2, .35, family=0), self.frame(.21, .36, family=0)
        before.memory[:, CONTACT] = 1.
        self.assertEqual(self.terms(before, after)["short_stance"].item(), 0.)
        before.memory[:, CONTACT_TIME] = .09
        lifted = self.terms(before, after)
        self.assertEqual(lifted.keys(), course.course_reward_scales(self.task.cfg).keys())
        self.assertEqual(lifted["short_stance"].item(), .5)
        self.assertEqual(lifted["short_swing"].item(), 0.)
        before.memory[:, CONTACT_TIME] = .18
        self.assertEqual(self.terms(before, after)["short_stance"].item(), 0.)
        after.memory[:, AIR_TIME] = .08
        self.assertEqual(self.terms(after, before)["short_swing"].item(), .5)
        after.memory[:, AIR_TIME] = .18
        self.assertEqual(self.terms(after, before)["short_swing"].item(), 0.)
        with self.assertRaises(ValueError):
            configure_a2_v5(self.task.cfg, 120000)

    def test_v5_conditional_stance_and_acceleration(self):
        configure_a2_v5(self.task.cfg, 110000)
        for x, weight in ((.1, 1.), (.85, .5)):
            before, after = self.frame(x, x), self.frame(x + .01, x + .01)
            before.memory[:, CONTACT] = .6
            before.memory[:, CONTACT_TIME] = .054
            after.memory[:, CONTACT] = .6
            self.assertEqual(self.terms(before, after)["short_stance"].item(), 0.)
            after.memory[:, CONTACT] = .2
            after.physical[:, JOINT_VELOCITY] = 1.2
            after.data.requires_grad_()
            terms = self.terms(before, after)
            self.assertAlmostEqual(terms["short_stance"].item(), weight * .2, places=6)
            self.assertAlmostEqual(terms["joint_acc_l2"].item(), weight * .5, places=6)
            (terms["short_stance"] + terms["joint_acc_l2"]).sum().backward()
            self.assertTrue(torch.isfinite(after.data.grad).all())
            self.assertTrue((after.data.grad[:, 130+CONTACT.start:130+CONTACT.stop] < 0).all())
            self.assertTrue((after.data.grad[:, JOINT_VELOCITY] > 0).all())
