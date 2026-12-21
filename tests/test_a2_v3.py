# Copyright (c) 2026-2027 zh
"""检查 V3 高台阶分布、平地对照及真实与想象终止的一致性。"""
import math
from types import SimpleNamespace
import unittest

import torch

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot, configure_a2_v2, configure_a2_v3
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import configure_eth_course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_curriculum import A2CourseCurriculum
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2CourseMap
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel


class V3CourseTests(unittest.TestCase):
    def setUp(self):
        cfg = config_for_robot("a2")
        cfg.experiment.eth_residual = cfg.experiment.route_tracking = True
        configure_eth_course(cfg)
        configure_a2_v2(cfg, 30000)
        configure_a2_v3(cfg, 60000)
        self.cfg = cfg

    def test_mixed_sampling(self):
        torch.manual_seed(17)
        course = A2CourseCurriculum(A2CourseMap(self.cfg.terrain), 4096)
        self.assertEqual(course.groups.bincount().tolist(), [409, 614, 1843, 1230])
        self.assertTrue((course.groups[course.flat_control] == 0).all())
        self.assertEqual(course.target_levels.tolist(), [9, 9])
        counts = torch.zeros(2, 10)
        for _ in range(50):
            course.sample(torch.arange(4096))
            for i in range(2):
                counts[i] += course.levels[course.family_ids == 2+i].bincount(minlength=10)
        expected = torch.tensor([.10 / 7] * 7 + [.15, .25, .50])
        torch.testing.assert_close(counts / counts.sum(1, keepdim=True), expected.expand(2, -1), atol=.006, rtol=0.)

    def test_termination(self):
        course = A2CourseCurriculum(A2CourseMap(self.cfg.terrain), 4)
        tilt = torch.deg2rad(torch.tensor([0., 0., 62., 68.]))
        state = SimpleNamespace(physical=torch.zeros(4, 4), memory=torch.ones(4, 6))
        state.physical[:, 3] = -tilt.cos()
        task = SimpleNamespace(cfg=self.cfg, a2=True, a2_failure_margins=lambda s: (
            torch.tensor([.13, .16, .40, .40]), torch.full((4,), -1.)))
        for _ in range(2):
            self.assertEqual(course.failure_flags(task, state).tolist(), [False, False, False, True])
        expected = [True, False, False, True]
        self.assertEqual(course.failure_flags(task, state).tolist(), expected)
        self.assertEqual(Go2ReferenceTaskModel.hard_termination(task, state).tolist(), expected)
        self.assertEqual((Go2ReferenceTaskModel.soft_termination(task, state) > .5).tolist(), expected)
