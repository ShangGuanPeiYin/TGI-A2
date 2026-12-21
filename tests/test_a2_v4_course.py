# Copyright (c) 2026-2027 zh
"""内容：验证多种台阶布局的上下行碰撞面、分段验收、步态晋级和统计。"""

import tempfile
import unittest

import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import TerrainGenerator

from src.tasks.locomotion.go2_supermimic.config.robots import (
    config_for_robot, configure_a2_v2, configure_a2_v3, configure_a2_v4, configure_a2_v5,
)
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import APPROACH, configure_eth_course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_curriculum import A2CourseCurriculum
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2CourseMap, A2Surface, V4_LAYOUTS, V5_LAYOUTS


def make_course(n, *, v5=False):
    cfg = config_for_robot("a2")
    cfg.experiment.eth_residual = cfg.experiment.route_tracking = True
    configure_eth_course(cfg)
    configure_a2_v2(cfg, 30000)
    configure_a2_v3(cfg, 60000)
    if v5:
        configure_a2_v5(cfg, 85000)
    else:
        configure_a2_v4(cfg, 85000)
    return A2CourseCurriculum(A2CourseMap(cfg.terrain), n)


class V4CourseTests(unittest.TestCase):
    def test_physical_geometry_in_both_directions(self):
        for v5, layouts in ((False, V4_LAYOUTS), (True, V5_LAYOUTS)):
            with self.subTest(v5=v5):
                self.check_geometry(make_course(16, v5=v5), layouts)

    def check_geometry(self, course, layouts):
        terrain = course.map
        generator = TerrainGenerator(terrain.generator)
        spec = mujoco.MjSpec()
        generator.compile(spec)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        terrain.bind(torch.as_tensor(generator.terrain_origins))
        with tempfile.TemporaryDirectory() as cache:
            terrain.cfg.field_cache_dir = cache
            surface = A2Surface(model, "cpu", terrain)
        self.assertEqual(course.segments.shape, (2, len(layouts), 42, 3))
        for direction, rows in enumerate(course.segments):
            origins = terrain.origins[:, 2 + direction].float()
            slabs, stairs, down = surface.route_geometry(origins)
            torch.testing.assert_close(rows, slabs)
            self.assertTrue(stairs.all() and (down == bool(direction)).all())
            torch.testing.assert_close(surface.progress_goal(origins), slabs[:, -1, 0] + .55)
            for level, flights in enumerate(layouts):
                x, y, z = origins[level].tolist()
                row = rows[level]
                height = sum(flights) * course.heights[level]
                self.assertAlmostEqual(z, direction * height, places=5)
                self.assertAlmostEqual(row[-1, 2].item(), (1-direction) * height, places=5)
                self.assertAlmostEqual(row[-1, 0].item(), APPROACH + sum(flights) * course.treads[level].item()
                                       + (len(flights)-1), places=5)
                self.assertEqual(int((row[:, 2].diff() != 0).sum()), sum(flights))
                for left, right, top in row.tolist():
                    if left == right:
                        self.assertEqual((left, top), (row[-1, 0], row[-1, 2]))
                        continue
                    cx = x + .5 * (left + right)
                    hit = np.array([-1], dtype=np.int32)
                    dist = mujoco.mj_ray(model, data, np.array([cx, y, 10.]), np.array([0., 0., -1.]), None, 1, -1, hit)
                    self.assertAlmostEqual(10. - dist, top, places=5)
                    self.assertAlmostEqual(surface.height_unchecked(torch.tensor([[cx, y]])).item(), top, places=4)
                    if top > 0.:
                        # 最低 4 cm 台阶的板底离地 1.5 cm，取板底和地面间的空隙。
                        sdf = surface.signed_distance(torch.tensor([[cx, y, top-.0125], [cx, y, top-.0325]]))
                        self.assertLess(sdf[0].item(), 0.)
                        self.assertGreater(sdf[1].item(), 0.)

    def test_mixed_and_strict_goals(self):
        course = make_course(16)
        course.set_route(torch.arange(2, 4).repeat_interleave(8), torch.arange(8).repeat(2))
        rows = course.segments.flatten(0, 1)
        support = torch.ones(16, 4, dtype=torch.bool)

        def visit(index, active):
            left, right, top = rows[:, index].unbind(-1)
            x = (left+right) * .5 if index else torch.full_like(top, .6)
            pos = torch.stack((x, torch.zeros_like(x), top - rows[:, 0, 2]), -1)
            local = pos + torch.tensor([0., 0., .45])
            feet = (pos + torch.tensor([0., 0., .032]))[:, None].expand(-1, 4, -1)
            return torch.stack((course._mixed_goal(local, feet, active), course._complete_route(local, feet, active)))

        # 只有第一阶和出口支撑时，连续、分段和下行都不得通关。
        visit(1, support)
        self.assertFalse(visit(-1, support).any())
        course.reset(torch.arange(16), torch.zeros(16, 2))
        for index in range(41):
            active = support & (rows[:, index, 0] < rows[:, index, 1])[:, None]
            self.assertFalse(visit(index, active).any())
        self.assertTrue(visit(-1, support).all())
        # 缺一级能通过分段检查，但不能获得逐级承重通过记录。
        course.reset(torch.arange(16), torch.zeros(16, 2))
        for index in range(41):
            if index != 2:
                visit(index, support)
        mixed, strict = visit(-1, support)
        self.assertTrue(mixed.all())
        self.assertFalse(strict.any())

    def test_sampling_before_after_promotion_and_resume(self):
        torch.manual_seed(17)
        course = make_course(4096)
        self.assertEqual(course.groups.bincount().tolist(), [819, 409, 1843, 1025])
        self.assertFalse(course.groups[course.flat_control].any())
        for streak, shares in ((1, [.05, .10, .15, .10, .20, .10, .15, .15]),
                               (2, [.03, .05, .07, .08, .17, .10, .20, .30])):
            course.flat_eval_streak = streak
            counts = torch.zeros(2, 8)
            for _ in range(50):
                course.sample(torch.arange(4096))
                for i in range(2):
                    counts[i] += course.levels[course.family_ids == 2+i].bincount(minlength=8)
            torch.testing.assert_close(counts / counts.sum(1, keepdim=True), torch.tensor(shares).expand(2, -1),
                                       atol=.007, rtol=0.)
        resumed = make_course(128)
        resumed.load_state_dict(course.state_dict())
        self.assertEqual(resumed.flat_eval_streak, 2)

    def test_metrics_distinguish_layouts(self):
        course = make_course(16)
        course.set_route(torch.arange(2, 4).repeat_interleave(8), torch.arange(8).repeat(2))
        passed = torch.arange(16) % 2 == 0
        course.settle(torch.arange(16), passed, ~passed)
        metrics = course.metrics()
        self.assertEqual(metrics["course/stairs_20cm_attempts"], 10)
        self.assertAlmostEqual(float(metrics["course/stairs_20cm_success_rate"]), .4)
        for direction in ("up", "down"):
            prefix = f"course/stairs_20cm_{direction}_"
            self.assertEqual(metrics[prefix + "attempts"], 5)
            self.assertEqual(metrics[prefix + "4x2_success_rate"], 1.)
            self.assertEqual(metrics[prefix + "2x4_success_rate"], 0.)
            self.assertEqual(metrics[prefix + "40_attempts"], 1)
            self.assertEqual(metrics[f"course/stairs_8cm_{direction}_attempts"], 1)

    def test_v5_every_height_and_layout_is_sampled(self):
        torch.manual_seed(17)
        course = make_course(4096, v5=True)
        self.assertEqual(course.heights, (.04, .05, .06, .07, .08, .10, .11, .14, .17) + (.20,) * 5)
        for streak, expected in ((0, .70), (2, .85)):
            course.flat_eval_streak = streak
            counts = torch.zeros(2, 14)
            for _ in range(20):
                course.sample(torch.arange(4096))
                for i in range(2):
                    counts[i] += course.levels[course.family_ids == 2+i].bincount(minlength=14)
            self.assertTrue((counts > 0).all())
            shares = counts[:, 9:].sum(1) / counts.sum(1)
            torch.testing.assert_close(shares, torch.full_like(shares, expected), atol=.015, rtol=0.)
        metrics = course.metrics()
        for direction in ("up", "down"):
            self.assertIn(f"course/stairs_4cm_{direction}_attempts", metrics)
            self.assertIn(f"course/stairs_20cm_{direction}_40_attempts", metrics)

    def test_v5_long_stair_allocation_after_resume(self):
        torch.manual_seed(27)
        source = make_course(4096, v5=True)
        self.assertEqual(source.groups.bincount().tolist(), [819, 409, 1843, 1025])
        source.flat_eval_streak = 2
        cfg = source.map.cfg
        cfg.v5_up_share = .36
        cfg.v5_promoted_20cm = (.06, .11, .08, .22, .38)
        course = A2CourseCurriculum(A2CourseMap(cfg), 4096)
        course.load_state_dict(source.state_dict())
        counts = torch.zeros(2, 14)
        for _ in range(32):
            course.sample(torch.arange(4096))
            for i in range(2):
                counts[i] += course.levels[course.family_ids == 2+i].bincount(minlength=14)
        self.assertEqual(course.family_ids.bincount().tolist(), [819, 409, 1474, 1394])
        self.assertFalse(course.family_ids[course.flat_control].any())
        self.assertTrue((counts > 0).all())
        actual = counts[:, 9:] / counts.sum(1, keepdim=True)
        torch.testing.assert_close(actual, torch.tensor(cfg.v5_promoted_20cm).expand(2, -1), atol=.01, rtol=0.)
