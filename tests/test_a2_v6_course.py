# Copyright (c) 2026-2027 zh
"""V6 课程、碰撞面、方向、停滞和晋级的可重复检查。
用法：PYTHONPATH=.:tests python -m unittest test_a2_v6_course
"""
import math
import unittest

import torch

import test_a2_v4_course as v4
import test_a2_v4_rewards as rewards
from src.tasks.locomotion.go2_supermimic.config.robots import configure_a2_v6
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import V6_LAYOUTS
from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import ReverseSchedule
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import FEET, KNEES, LEG_CONTACT_FORCE, POSE, FOOT_CONTACT_FORCE


def course(n, *, legacy=False, posture=False):
    cfg = v4.config_for_robot("a2")
    cfg.experiment.eth_residual = cfg.experiment.route_tracking = True
    v4.configure_eth_course(cfg)
    v4.configure_a2_v2(cfg, 30000)
    v4.configure_a2_v3(cfg, 60000)
    v4.configure_a2_v5(cfg, 85000)
    configure_a2_v6(cfg, 110000)
    cfg.terrain.posture_course = posture
    if legacy:
        cfg.terrain.core_rows = 18
    return v4.A2CourseCurriculum(v4.A2CourseMap(cfg.terrain), n)


class V6Tests(unittest.TestCase):
    def test_go2_does_not_require_course_fields(self):
        cfg = v4.config_for_robot("go2")
        self.assertNotIn("flat_front_shank", rewards.course.course_reward_scales(cfg))

    def test_posture_snapshot_contract(self):
        with self.assertRaisesRegex(ValueError, "20-row"):
            ReverseSchedule("cpu", 18, posture=True)
        with self.assertRaisesRegex(ValueError, "posture_course"):
            ReverseSchedule("cpu").load_state_dict(ReverseSchedule("cpu", posture=True).state_dict())

    def test_posture_migration_and_retreat(self):
        old = course(64)
        old.schedule.stage = [2, 4]
        old.schedule.stale = [25, 3]
        old.target_levels[:] = torch.tensor([14, 19])
        old.window_count.fill_(17)
        c = course(4096, posture=True)
        c.load_state_dict(old.state_dict())
        self.assertEqual(c.target_levels.tolist(), [4, 19])
        self.assertEqual(c.window_count.tolist(), [0, 17])
        self.assertEqual(c.schedule.stale, [0, 0])
        torch.manual_seed(18)
        c.sample(torch.arange(4096))
        self.assertTrue((c.levels[c.family_ids == 2] == 4).all())
        self.assertTrue(c.reverse[c.family_ids == 3].all())
        self.assertTrue(.25 < float((c.levels[c.family_ids == 1] == 19).float().mean()) < .45)
        for _ in range(2):
            c.update_reverse_schedule([[26, 29], [20, 12]])
        self.assertEqual(c.schedule.targets(), [6, 19])
        restored = course(32, posture=True)
        restored.load_state_dict(c.state_dict())
        self.assertEqual(restored.schedule.state_dict(), c.schedule.state_dict())
        for _ in range(5):
            restored.update_reverse_schedule([[10, 5], [26, 25]])
        self.assertEqual(restored.schedule.targets(), [4, 18])
        torch.testing.assert_close(restored.schedule.cdf[0].diff(prepend=torch.zeros(1))[[4,6]], torch.tensor([.9,.1]))
        path = [4,6,7,8,9,12,14,13,15,16,17]
        for level in path:
            self.assertEqual(restored.schedule.targets()[0], level)
            for _ in range(2):
                restored.update_reverse_schedule([[28, 26], [26, 26]])
        self.assertTrue(restored.schedule.done[0])

    def test_posture_clearance_unloaded_and_gradient(self):
        f = rewards.V4RewardTests()
        f.setUp()
        cfg = f.task.cfg
        rewards.configure_a2_v5(cfg, 110000)
        configure_a2_v6(cfg, 135000)
        cfg.terrain.posture_course = True
        for family in (0, 1, 2, 3):
            a, b = [f.frame(x, 1.03, .20, family) for x in (.85, .86)]
            b.physical[:, KNEES] = b.physical[:, FEET]
            b.physical[:, KNEES].view(4, 3)[0, 2] -= .045
            b.physical[:, FOOT_CONTACT_FORCE] = 0.
            b.data.requires_grad_()
            terms = f.terms(a,b)
            if family != 2:
                self.assertEqual(float(terms["front_leg_clearance"].detach()), 0.)
                self.assertEqual(float(terms["flat_front_shank"].detach()), 0.)
                continue
            for key in ("front_leg_clearance", "flat_front_shank"):
                self.assertGreater(float(terms[key].detach()), 0.)
                grad, = torch.autograd.grad(terms[key].sum(), b.data, retain_graph=True)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertLess(float(grad[0,KNEES.start+2]), 0.)
        a,b = [f.frame(x, 1.03, .2) for x in (.85,.86)]
        b.physical[:, rewards.course.GRAVITY.start] = -.6
        walk = f.terms(a,b)
        self.assertEqual(float(walk["body_orientation_l2"]), 0.)
        b.physical[:, LEG_CONTACT_FORCE] = 240.
        hit = f.terms(a,b)
        self.assertLess(float(hit["command_progress"]), float(walk["command_progress"])*.3)
        self.assertLess(float(f.terms(b,a)["command_progress"]), 0.)
        b.physical[:, rewards.course.GRAVITY.start] = .6
        self.assertGreater(float(f.terms(a,b)["body_orientation_l2"]), 0.)

    def test_geometry(self):
        c = course(32)
        v4.V4CourseTests.check_geometry(self, c, V6_LAYOUTS)
        self.assertEqual(c.layouts[14], (30,))
        self.assertEqual(c.layouts[17], (30,))
        self.assertAlmostEqual(c.segments[1, 17, 0, 2].item(), 6.6, places=5)
        self.assertEqual(c.layouts[18:], ((6,), (6,)))
        self.assertEqual(c.heights[18:], (.12, .13))
        torch.testing.assert_close(c.treads[18:], torch.tensor([.27, .26]))
        v4.V4CourseTests.check_geometry(self, course(32, legacy=True), V6_LAYOUTS[:18])

    def test_groups_and_stats(self):
        c = course(4096)
        c.sample(torch.arange(4096))
        self.assertEqual(c.groups.bincount().tolist(), [819, 410, 1229, 1638])
        self.assertTrue((c.reverse == (c.groups == 3)).all())
        self.assertTrue((c.levels[c.family_ids == 3] == 4).all())
        self.assertTrue((c.levels[c.family_ids == 2] == 9).all())
        c.attempted.view(4, -1)[2, 14] = 10
        c.passed.view(4, -1)[2, 14] = 8
        c.attempted.view(4, -1)[3, 17] = 20
        c.passed.view(4, -1)[3, 17] = 2
        c.attempted.view(4, -1)[3, 18:] = 100
        metrics = c.metrics()
        self.assertEqual(int(metrics["course/stairs_12cm_down_attempts"]), 100)
        self.assertEqual(int(metrics["course/stairs_20cm_attempts"]), 10)
        self.assertEqual(int(metrics["course/stairs_22cm_attempts"]), 20)
        self.assertAlmostEqual(float(metrics["course/stairs_20cm_success_rate"]), .8)
        self.assertAlmostEqual(float(metrics["course/stairs_22cm_success_rate"]), .1)

    def test_review_after_nonmonotonic_targets(self):
        schedule = ReverseSchedule("cpu")
        up = (9, 12, 14, 15, 16, 17)
        down = (4, 5, 6, 18, 19, 7, 8) + up
        draws = (torch.arange(10000) + .5) / 10000
        for step in range(len(down)):
            for family, path in ((2, up), (3, down)):
                stage = min(step, len(path)-1)
                target = path[stage]
                self.assertEqual(schedule.targets()[family-2], target)
                review = path[:stage]
                if stage:
                    review += tuple(range(9 if family == 2 else 4))
                if 14 in review or (family == 2 and target == 14):
                    review += (13,)
                expected = torch.zeros(20)
                expected[target] = 1. if not stage else (.2 if target == 15 else .6)
                if review:
                    expected[list(review)] = (1. - expected[target]) / len(review)
                sample = schedule.sample(torch.full_like(draws, family), draws)
                torch.testing.assert_close(sample.bincount(minlength=20) / len(draws), expected,
                                           atol=.00011, rtol=0.)
            for _ in range(2):
                schedule.update([[26, 26], [26, 26]])

    def test_extend_legacy_state_without_losing_history(self):
        old = course(64, legacy=True)
        old.schedule.stage = [5, 3]
        old.schedule.stale = [1, 3]
        old.schedule.best = [24, 17]
        old.schedule.streak = [1, 0]
        old.schedule.refresh()
        self.assertEqual(old.schedule.targets(), [17, 7])
        old.target_levels[:] = torch.tensor(old.schedule.targets())
        old.sample(torch.arange(64))
        old.window_count.fill_(25)
        old.window[:, :25] = 1
        keys = ("attempted", "passed", "fallen", "stall_count", "strict_count",
                "rear_count", "landing_count", "progress_sum")
        for i, key in enumerate(keys):
            getattr(old, key).copy_(torch.arange(72) + i)
        state = old.state_dict()
        legacy = course(32, legacy=True)
        legacy.load_state_dict(state)
        self.assertEqual(legacy.schedule.state_dict(), old.schedule.state_dict())
        torch.testing.assert_close(legacy.schedule.cdf, old.schedule.cdf)
        torch.testing.assert_close(legacy.window, old.window)
        c = course(128)
        c.load_state_dict(state)
        self.assertEqual(c.schedule.targets(), [17, 18])
        self.assertEqual(c.target_levels.tolist(), [17, 18])
        self.assertEqual(c.schedule.stale, [0, 0])
        self.assertEqual(c.schedule.best, [-1, -1])
        self.assertEqual(c.schedule.streak, [0, 0])
        self.assertEqual(c.window_count.tolist(), [25, 0])
        torch.testing.assert_close(c.window[0], old.window[0])
        self.assertFalse(c.window[1].any())
        for key in keys:
            values = getattr(c, key).view(4, 20)
            torch.testing.assert_close(values[:, :18], state[key].view(4, 18))
            self.assertFalse(values[:, 18:].any())
        # 续训保存后再次恢复，新增阶段已积累的成绩与窗口不能再次清空。
        c.update_reverse_schedule([[26, 26], [26, 27]])
        self.assertFalse(c.schedule.done[0])
        c.window_count[1] = 8
        c.window[1, :8] = 1
        restored = course(32)
        restored.load_state_dict(c.state_dict())
        self.assertEqual(restored.schedule.state_dict(), c.schedule.state_dict())
        torch.testing.assert_close(restored.window, c.window)
        restored.update_reverse_schedule([[26, 26], [26, 27]])
        self.assertEqual(restored.target_levels.tolist(), [17, 19])
        self.assertFalse(restored.window[1].any())

    def test_independent_gates(self):
        schedule = ReverseSchedule("cpu")
        self.assertFalse(schedule.update([[26, 32], [32, 25]]))
        self.assertFalse(schedule.update([[27, 26], [32, 25]]))
        self.assertEqual(schedule.targets(), [12, 4])
        self.assertFalse(schedule.update([[26, 26], [32, 25]]))
        self.assertTrue(schedule.update([[26, 26], [32, 25]]))
        for _ in range(2 * max(map(len, schedule.paths))):
            schedule.update([[26, 26], [26, 26]])
        self.assertTrue(all(schedule.done))
        self.assertEqual(schedule.targets(), [17, 17])
        schedule.update([[25, 26], [26, 26]])
        self.assertFalse(schedule.done[0])

    def test_front_shank_and_leg_contact(self):
        fixture = rewards.V4RewardTests()
        fixture.setUp()
        cfg = fixture.task.cfg
        rewards.configure_a2_v5(cfg, 110000)
        configure_a2_v6(cfg, 135000)
        for family in (0, 1, 2, 3):
            for dz, penalty in ((-.12, 2./3), (0., .5), (.13, 0.)):
                a, b = [fixture.frame(x, 1., family=family) for x in (.8, .81)]
                p = b.physical
                p[:, LEG_CONTACT_FORCE] = 120.
                p[:, KNEES].view(4, 3)[1, 2] = p[:, FEET].view(4, 3)[1, 2] + dz
                b.data.requires_grad_()
                terms = fixture.terms(a, b)
                self.assertEqual(terms.keys(), rewards.course.course_reward_scales(cfg).keys())
                self.assertAlmostEqual(float(terms["up_leg_contact"]), math.tanh(1.) if family == 2 else 0.)
                self.assertAlmostEqual(float(terms["flat_front_shank"]), penalty if family == 2 else 0., places=6)
                if family == 2 and penalty:
                    terms["flat_front_shank"].sum().backward()
                    self.assertTrue(torch.isfinite(b.data.grad).all())
                    self.assertLess(float(b.data.grad[0, KNEES.start + 5]), 0.)
        for x in (.92, 1.02):
            a, b = [fixture.frame(t, x) for t in (.80, .81)]
            if x > .95:
                b.physical[:, FOOT_CONTACT_FORCE] = 0.
            b.physical[:, KNEES] = b.physical[:, FEET]
            self.assertEqual(float(fixture.terms(a, b)["flat_front_shank"]), 0.)

    def test_negative_stall_and_progress(self):
        c = course(2)
        command = torch.tensor([[-.2, 0., 0.], [-.3, 0., 0.]])
        for i in range(152):
            c.max_progress[1] = .004 * i
            c._update_stall(torch.full((2,), 200+i), command, .02)
        self.assertEqual(c.stalled.tolist(), [True, False])
        fixture = rewards.V4RewardTests()
        fixture.setUp()
        fixture.task.cfg.terrain.course_v6 = True
        a, b = [fixture.frame(x, 1., family=3) for x in (.8, .805)]
        for s in (a, b):
            s.command[:, 0] = -.25
            s.physical[:, POSE.stop-1] = math.pi
        self.assertGreater(float(fixture.terms(a, b)["command_progress"]), .99)
        self.assertLess(float(fixture.terms(b, a)["command_progress"]), -.99)
        self.assertEqual(float(fixture.terms(a, a)["command_progress"]), 0.)
        b.physical[:, POSE.stop-1] = 0.
        self.assertEqual(float(fixture.terms(a, b)["command_progress"]), 0.)
        b.physical[:, POSE.stop-1] = math.pi
        b.physical[:, FOOT_CONTACT_FORCE] = 0.
        self.assertEqual(float(fixture.terms(a, b)["command_progress"]), 0.)
