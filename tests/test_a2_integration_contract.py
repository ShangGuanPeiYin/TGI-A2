# Copyright (c) 2026-2027 zh
"""内容：验证真实终态的价值、固定平地对照及机器人任务配置。"""

import unittest

import torch

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_curriculum import A2CourseCurriculum
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2CourseMap
from src.tasks.locomotion.go2_supermimic.rl.a2_runner import physical_returns


class A2Contract(unittest.TestCase):
    def test_physical_bootstrap_stops_at_reset(self):
        rewards = torch.tensor([[1., 1., 1.], [10., 10., 10.]])
        bootstrap = torch.tensor([[3., 3., 3.], [4., 4., 4.]])
        terminated = torch.tensor([[True, False, False], [False, False, False]])
        truncated = torch.tensor([[False, True, False], [False, False, False]])
        value = physical_returns(rewards, bootstrap, terminated, truncated, .5)
        torch.testing.assert_close(value[0], torch.tensor([1., 2.5, 7.]))

    def test_flat_control_survives_course_advancement(self):
        cfg = config_for_robot("a2")
        self.assertEqual(cfg.terrain.mode, "rough")
        course = A2CourseCurriculum(A2CourseMap(cfg.terrain), 96)
        ids = torch.arange(96)
        course.frontier[:] = 8
        torch.manual_seed(103)
        course.sample(ids)
        self.assertTrue((course.family_ids[course.flat_control] == 0).all())
        self.assertTrue((course.levels[course.flat_control] == 0).all())
        self.assertTrue(((course.family_ids == 2) & (course.levels == 5)).any())

    def test_robot_observation_width(self):
        self.assertEqual(config_for_robot("go2").env.num_observations, 47)
        self.assertEqual(config_for_robot("a2").env.num_observations, 256)
