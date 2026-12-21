# Copyright (c) 2026-2027 zh
"""内容：验证 A2 双向对角小跑的奖励梯度、低阶重置和重载。
用法：PYTHONPATH=.:tests python -m unittest test_a2_stair_trot
"""
import unittest

import torch

import test_a2_v4_rewards as base
from src.tasks.locomotion.go2_supermimic.config.robots import configure_a2_v6
from src.tasks.locomotion.go2_supermimic.mdp import a2_course as course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import course_segments, stair_layouts
from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import ReverseSchedule, TROT_PATH
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, FOOT_CONTACT_FORCE, GRAVITY
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTACT, CONTACT_TIME
from src.tasks.locomotion.go2_supermimic.rl.a2_v6_evaluation import cases


class TrotTest(unittest.TestCase):
    def setUp(self):
        self.fixture = base.V4RewardTests()
        self.fixture.setUp()
        task = self.fixture.task
        cfg = task.cfg
        base.configure_a2_v5(cfg, 110000)
        configure_a2_v6(cfg, 135000)
        cfg.terrain.posture_course = cfg.terrain.trot_course = True
        task.surface.map.rows = 20
        task.surface.slabs = course_segments(cfg.terrain, "cpu")

    def state(self, support, family=2, x=1.05):
        s = self.fixture.frame(x, 1.03, .2, family)
        s.command[:, 0] = -.2 if family == 3 else .25
        s.physical[:, CONTACT_FOUND] = torch.tensor(support)
        s.memory[:, CONTACT] = torch.tensor(support)
        s.memory[:, CONTACT_TIME] = s.memory[:, CONTACT] * .5
        s.physical[:, FOOT_CONTACT_FORCE].view(4, 3)[:, 2] = -50 * torch.tensor(support)
        return s

    def test_transfer_and_pairing(self):
        all_four = self.state([1, 1, 1, 1])
        diagonal = self.state([1, 0, 0, 1], x=1.055)
        other = self.state([0, 1, 1, 0])
        stable = self.fixture.terms(all_four, diagonal)
        self.assertEqual(stable.keys(), course.course_reward_scales(self.fixture.task.cfg).keys())
        for key in ("stair_pair", "stair_support", "stair_transfer"):
            self.assertEqual(float(stable[key]), 0.)
        self.assertGreater(self.fixture.terms(other, diagonal)["stair_transfer"], .9)
        self.assertGreater(self.fixture.terms(all_four, self.state([1, 1, 0, 0]))["stair_pair"], .9)
        single = self.state([1, 0, 0, 0], x=1.055)
        terms = self.fixture.terms(all_four, single)
        self.assertEqual(float(terms["stair_support"]), 1.)
        self.assertLess(terms["command_progress"], stable["command_progress"])
        self.assertLess(self.fixture.terms(diagonal, self.state([1, 0, 0, 0]))["command_progress"], 0.)
        all_four.memory[:, CONTACT_TIME] = .04
        self.assertGreater(self.fixture.terms(all_four, diagonal)["stair_timing"], stable["stair_timing"])

    def test_flat_unchanged_and_down_gradient(self):
        for family in (0, 1, 2, 3):
            a = self.state([1, 1, 1, 1], family)
            b = self.state([1, 0, 0, .5], family, 1.055)
            b.data.requires_grad_()
            terms = self.fixture.terms(a, b)
            if family < 2:
                self.assertTrue(all(float(terms[k].detach()) == 0. for k in course.TROT_SCALES))
                continue
            loss = sum(terms[k] for k in course.TROT_SCALES)
            grad, = torch.autograd.grad(loss.sum(), b.data)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertLess(float(grad[0, CONTACT_FOUND.stop - 1]), 0.)
            self.assertGreater(float(grad[0, GRAVITY.start]), 0.)

    def test_low_start_continuous_resume(self):
        old = ReverseSchedule("cpu", posture=True)
        old.stage, old.highest = [4, 4], [4, 4]
        c = ReverseSchedule("cpu", posture=True, trot=True)
        c.load_state_dict(old.state_dict())
        self.assertEqual(c.targets(), [4, 4])
        self.assertEqual(c.highest, [0, 0])
        layouts = stair_layouts(self.fixture.task.cfg.terrain)
        self.assertEqual(layouts[4], (6,))
        self.assertEqual([layouts[i] for i in TROT_PATH[7:11]], [(8,), (20,), (30,), (40,)])
        self.assertEqual(cases("gate", [4, 4], trot=True),
                         [(2, 4, .3), (2, 4, .4), (3, 4, -.3), (3, 4, -.24)])
        for _ in range(2):
            c.update([[27, 27], [1, 31]])
        new = ReverseSchedule("cpu", posture=True, trot=True)
        new.load_state_dict(c.state_dict())
        self.assertEqual(new.targets(), [5, 4])
        for k, level in enumerate(TROT_PATH):
            c.stage = c.highest = [k, k]
            c.refresh()
            self.assertTrue((c.cdf.diff(dim=1) >= 0.).all())
            self.assertTrue((c.cdf[:, -1] == 1.).all())
            self.assertEqual(c.targets(), [level, level])

    def test_stair_bearing_and_transfer_overlap(self):
        old = self.state([1, 1, 1, 1])
        diagonal = self.state([1, 0, 0, 1], x=1.055)
        old.memory[:, CONTACT_TIME] = .02
        self.assertGreater(self.fixture.terms(old, diagonal)["stair_transfer"], .8)
        old.memory[:, CONTACT_TIME] = .12
        self.assertEqual(self.fixture.terms(old, diagonal)["stair_transfer"], 0.)
        diagonal.physical[:, FOOT_CONTACT_FORCE].view(4, 3)[3] = torch.tensor([20., 0., -15.])
        terms = self.fixture.terms(old, diagonal)
        self.assertEqual(terms["stair_support"], 1.)
        self.assertEqual(terms["command_progress"], 0.)

    def test_timing_quick_step_and_diagonal_lag(self):
        from src.tasks.locomotion.go2_supermimic.mdp.state_spec import AIR_TIME
        a = self.state([1, 0, 0, 1], family=3)
        b = self.state([0, 1, 1, 0], family=3)

        def cost(hold, swing, dt):
            a.memory[:, CONTACT_TIME] = hold * a.memory[:, CONTACT]
            a.memory[:, AIR_TIME] = swing * (1. - a.memory[:, CONTACT])
            terms = {"body_orientation_l2": torch.zeros(1), "leg_collision": torch.zeros(1)}
            task = torch.ones(1, dtype=torch.bool)
            course._trot_terms(a, b, terms, task, task, torch.tensor([.20]), torch.tensor([.7]), 1., dt)
            return float(terms["stair_timing"]) * .5 * dt

        self.assertEqual(cost(.67, .33, .02), 0.)
        early = cost(.25, .15, .02)
        self.assertGreater(early, .03)
        self.assertAlmostEqual(early, cost(.25, .15, .01))
        a.memory[:, CONTACT_TIME] = torch.tensor([[.32, 0., 0., .09]])
        self.assertGreater(self.fixture.terms(a, a)["stair_timing"], .1)

    def test_paced_heights_and_resume(self):
        from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import stair_dimensions
        from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import PACED_PATH
        cfg = self.fixture.task.cfg.terrain
        cfg.core_rows = 25
        heights, treads = stair_dimensions(cfg)
        layouts = stair_layouts(cfg)
        self.assertEqual(len(layouts), len(treads))
        self.assertEqual([round(100 * heights[i]) for i in PACED_PATH[:13]], list(range(8, 21)))
        self.assertEqual([layouts[i] for i in PACED_PATH[12:16]], [(8,), (20,), (30,), (40,)])
        old = ReverseSchedule("cpu", 20, posture=True, trot=True)
        old.stage = [5, 1]
        c = ReverseSchedule("cpu", 25, posture=True, trot=True)
        c.load_state_dict(old.state_dict())
        self.assertEqual(c.targets(), [4, 4])
        for i, row in enumerate(PACED_PATH):
            self.assertEqual(c.targets(), [row, row])
            self.assertTrue((c.cdf.diff(dim=1) >= 0.).all())
            self.assertTrue((c.cdf[:, -1] == 1.).all())
            self.assertTrue((c.cdf[:, row] > c.cdf[:, row-1]).all())
            c.update([[27, 27]] * 2)
            c.load_state_dict(c.state_dict())
            self.assertEqual(c.streak, [1, 1])
            c.update([[27, 27]] * 2)
        self.assertTrue(all(c.done))

    def test_nominal_and_noisy_routes(self):
        self.assertEqual(cases("long40", None, trot=True), [(3, 13, -.30), (2, 13, .25), (3, 13, -.20)])
        self.assertEqual(cases("noisy", [21, 24], trot=True), cases("gate", [21, 24], trot=True))

    def test_break_invalidates_transfer(self):
        from src.tasks.locomotion.go2_supermimic.rl.a2_v6_evaluation import _transfer
        overlap = torch.zeros(4)
        for count, run, pair in [([4]*4, 2, 0), ([1, 2, 3, 0], 0, 0), ([4]*4, 2, 0), ([2]*4, 0, -1)]:
            overlap, safe = _transfer(overlap, torch.full((4,), run), torch.tensor(count),
                                      torch.ones(4, dtype=torch.bool), torch.full((4,), pair), .02)
        self.assertEqual(safe.tolist(), [False, False, True, False])
        self.assertEqual(overlap.tolist(), [0.] * 4)
