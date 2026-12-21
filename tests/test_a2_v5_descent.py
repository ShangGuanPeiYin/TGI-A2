# Copyright (c) 2026-2027 zh
"""内容：用两条异步结束的首回合验证 V5 长下楼评估。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts import evaluate_a2
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import V5_LAYOUTS, V5_RISES
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import VELOCITY_HEADING


class V5DescentTests(unittest.TestCase):
    def test_first_episode_latch_and_peak(self):
        env = Mock()
        a = env.adapter
        a.device, a.num_envs, a.step_dt = "cpu", 2, .25
        c = a.terrain_curriculum
        c.v2, c.v6 = True, False
        c.map.cfg = SimpleNamespace(course_v5=True, course_v4=True, v5_full=True, course_v6=False)
        c.layouts, c.heights = V5_LAYOUTS, V5_RISES
        c.failure_reasons = torch.zeros(3, 2, dtype=torch.bool)
        c.last_stalled = c.last_rear_first = c.last_landing_seen = torch.zeros(2, dtype=torch.bool)
        a.get_state.return_value = SimpleNamespace(latch=torch.tensor([[True, False, False, False]] * 2))
        a.task.support_latch.side_effect = lambda state: state.latch
        a.task.world_position.return_value = a.task.tracking_velocity.return_value = torch.zeros(2, 3)
        # 第一行第一拍完成，重置后的 9 m/s 和两个新足印都不得计入。
        steps = iter([([[1, 1, 0, 0], [1, 1, 0, 0]], [1., .4], [True, False]),
                      ([[0, 1, 1, 1], [0, 1, 1, 0]], [9., 1.2], [False, True])])

        def step(action):
            feet, drops, done = next(steps)
            state = SimpleNamespace(latch=torch.tensor(feet, dtype=torch.bool), physical=torch.zeros(2, 7))
            state.physical[:, VELOCITY_HEADING.stop-1] = -torch.tensor(drops)
            a.last_course_success = c.last_strict_success = torch.tensor(done)
            return {}, None, torch.zeros(2, dtype=torch.bool), torch.tensor(done), {"final_state": state}

        env.step.side_effect = step
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "down40.json"
            args = ["evaluate_a2.py", "model.pt", "--num-envs", "2", "--seed", "91", "--seconds", "1",
                    "--v5-descent-output", str(output)]
            with patch("sys.argv", args), patch.object(evaluate_a2, "make_playback", return_value=(env, Mock())) as make:
                evaluate_a2.main()
            self.assertEqual(make.call_args.kwargs["evaluation_seed"], 91)
            c.set_route.assert_called_once_with(3, V5_LAYOUTS.index((40,)))
            report = json.loads(output.read_text())
        self.assertEqual(report["strict_without_overspeed"], 1)
        self.assertEqual(report["peak_drop_over_1mps_rate"], .5)
        self.assertAlmostEqual(report["mean_peak_descent_mps"], 1.1)
        self.assertEqual(report["min_hz"], 0.)
        self.assertAlmostEqual(report["max_hz"], 8/3, places=6)
        torch.testing.assert_close(torch.tensor(report["foot_frequency_hz"]), torch.tensor([0., 8/3, 4/3, 0.]))


class TrainingGaitTests(unittest.TestCase):
    def test_reduce_foot_counts_before_extrema_and_clear(self):
        from src.tasks.locomotion.go2_supermimic.rl.a2_runner import GaitWindow
        window = GaitWindow(torch.tensor([0]), torch.tensor([1, 2]), .25)
        # 交错触地时，每拍的最小值为零，整窗的最小值大于零。
        feet = torch.tensor([[1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
        window.add(feet, torch.tensor([-3., -1., -1.5]), torch.tensor([True, True]))
        window.add(~feet, torch.tensor([-4., -.5, 1.]), torch.tensor([True, True]))
        self.assertEqual(window.read(), {"gait/flat_min_hz": 2., "gait/flat_max_hz": 2.,
                                        "gait/down_min_hz": 2., "gait/down_max_hz": 2.,
                                        "gait/down_peak_drop_mps": 1.5, "gait/down_drop_over_1_frame_rate": .25})
        window.clear()
        window.add(feet, torch.tensor([-2., -.75, -.25]), torch.tensor([True, True]))
        self.assertEqual(window.read()["gait/down_min_hz"], 0.)
        self.assertEqual(window.read()["gait/down_max_hz"], 4.)
        self.assertEqual(window.read()["gait/down_peak_drop_mps"], .75)

    def test_reverse_flat_rehearsal_excluded(self):
        from src.tasks.locomotion.go2_supermimic.rl.a2_runner import GaitWindow
        window = GaitWindow(torch.tensor([0]), torch.tensor([1, 2]), .25)
        feet = torch.ones((3, 4), dtype=torch.bool)
        window.add(feet, torch.tensor([0., -1.1, -4.]), torch.tensor([True, False]))
        window.add(feet, torch.tensor([0., -7., -.8]), torch.tensor([False, True]))
        metrics = window.read()
        self.assertAlmostEqual(metrics["gait/down_peak_drop_mps"], 1.1, places=5)
        self.assertEqual(metrics["gait/down_drop_over_1_frame_rate"], .5)
        self.assertEqual(metrics["gait/down_max_hz"], 4.)
