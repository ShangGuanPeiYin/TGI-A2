# Copyright (c) 2026-2027 zh
"""内容：验证双向楼梯采样、晋级窗口、宽松通关与失败计时。"""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import TerrainGenerator

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot, configure_a2_v2
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import configure_eth_course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2CourseMap
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_curriculum import A2CourseCurriculum


def make_course(n):
    cfg = config_for_robot("a2")
    cfg.experiment.eth_residual = cfg.experiment.route_tracking = True
    configure_eth_course(cfg)
    configure_a2_v2(cfg, 30000)
    return A2CourseCurriculum(A2CourseMap(cfg.terrain), n)


class V2CourseTests(unittest.TestCase):
    def test_ascent_descent_rays_match_every_tread(self):
        course = make_course(2)
        generator = TerrainGenerator(course.map.generator)
        spec = mujoco.MjSpec()
        generator.compile(spec)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for direction, levels in enumerate(course.segments):
            for level, segments in enumerate(levels.tolist()):
                x, y, z = generator.terrain_origins[level, direction + 2]
                self.assertAlmostEqual(z, segments[0][2], places=5)
                for left, right, top in segments:
                    point = np.array([x + .5 * (left + right), y, 3.])
                    hit = np.array([-1], dtype=np.int32)
                    dist = mujoco.mj_ray(model, data, point, np.array([0., 0., -1.]), None, 1, -1, hit)
                    self.assertAlmostEqual(3. - dist, top, places=5)

    def test_groups_and_independent_resume(self):
        course = make_course(4096)
        ids = torch.arange(4096)
        course.sample(ids)
        self.assertEqual(course.family_ids.bincount().tolist(), [614, 819, 1843, 820])
        self.assertEqual(int(course.flat_control.sum()), 128)
        self.assertFalse(course.family_ids[course.flat_control].any())
        self.assertEqual(course.segments.shape, (2, 10, 9, 3))
        up = ids[course.family_ids == 2][:256]
        down = ids[course.family_ids == 3][:256]
        course.levels[up], course.levels[down] = 2, 4
        passed = torch.ones(4096, dtype=torch.bool)
        failed = ~passed
        course.settle(up[:-1], passed, failed)
        course.settle(down, ~passed, passed)
        self.assertEqual(course.target_levels.tolist(), [2, 4])
        resumed = make_course(4096)
        resumed.load_state_dict(course.state_dict())
        resumed.settle(up[-1:], passed, failed)
        self.assertEqual(resumed.target_levels.tolist(), [3, 4])
        self.assertEqual(resumed.window_count.tolist(), [0, 256])
        # 连续 500 次成功把旧的 256 次下行失败全部移出窗口。
        resumed.settle(down, passed, failed)
        self.assertEqual(resumed.target_levels.tolist(), [3, 4])
        resumed.settle(down, passed, failed)
        self.assertEqual(resumed.target_levels.tolist(), [3, 5])
        self.assertEqual(int(resumed.metrics()["course/stairs_8cm_down_attempts"]), 768)

    def test_two_flights_skip_steps_and_underside(self):
        course = make_course(2)
        course.set_route(torch.tensor([2, 3]), 4)
        segments = course.segments[:, 4]
        support = torch.ones(2, 4, dtype=torch.bool)

        def visit(index, offset=0.):
            left, right, top = segments[:, index].unbind(-1)
            x = (left + right) * .5
            z = top - segments[:, 0, 2]
            local = torch.stack((x, x * 0, z + .45), -1)
            feet = torch.stack((x, x * 0, z + .032 + offset), -1)
            return course._mixed_goal(local, feet[:, None].expand(-1, 4, 3), support)

        self.assertFalse(visit(8).any())
        visit(2)
        visit(4)
        self.assertFalse(visit(8).any())
        visit(6)
        self.assertTrue(visit(8).all())
        course.reset(torch.arange(2), torch.zeros(2, 2))
        for _ in range(4):
            visit(1, -.1)
        self.assertFalse(course.invalid.any())
        visit(1, -.1)
        self.assertTrue(course.invalid.all())
        for index in (1, 4, 6):
            visit(index)
        self.assertFalse(visit(8).any())

    def test_stall_and_low_clearance(self):
        course = make_course(2)
        commands = torch.tensor([[.5, 0., 0.], [.25, 0., 0.]])
        for i in range(1, 250):
            course._update_stall(torch.full((2,), i), commands, .02)
        self.assertFalse(course.stalled.any())
        course._update_stall(torch.full((2,), 250), commands, .02)
        self.assertEqual(course.stalled.tolist(), [True, False])
        final = SimpleNamespace(physical=torch.tensor([[0., 0., 0., -1.]] * 2))
        task = SimpleNamespace(cfg=SimpleNamespace(reward=SimpleNamespace(fall_angle=1.01, min_clearance=.18)),
                               a2_failure_margins=lambda state: (torch.tensor([.16, .3]), torch.tensor([-.1, -.1])))
        for _ in range(2):
            self.assertFalse(course.failure_flags(task, final).any())
        self.assertEqual(course.failure_flags(task, final).tolist(), [True, False])
        course.reset(torch.arange(2), torch.zeros(2, 2))
        self.assertFalse(course.failure_flags(task, final).any())
