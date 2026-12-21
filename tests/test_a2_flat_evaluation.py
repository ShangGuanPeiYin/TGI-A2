# Copyright (c) 2026-2027 zh
"""内容：验证平地考核逐回合的直行条件以及 ETH 步频、滑移和晋级门槛。"""
import copy
import unittest

import torch

from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import SPEEDS, episode_passes, passing_report


class FlatEvaluationTests(unittest.TestCase):
    def test_success_requires_whole_episode_and_entire_path(self):
        progress = torch.tensor([6., 4.79, 7.21, 6., 6., 6.])
        peak = torch.tensor([.5, 0., 0., .501, 0., 0.])
        fell = torch.tensor([False, False, False, False, True, False])
        complete = torch.tensor([True, True, True, True, True, False])
        self.assertEqual(episode_passes(progress, peak, fell, complete, .5).tolist(),
                         [True, False, False, False, False, False])

    def test_every_speed_must_pass_but_gait_is_diagnostic(self):
        reference = {"cases": {str(v): {"success_rate": .95, "slip_mps": .04, "strides": [10] * 4,
                                        "support_samples": [100] * 4, "frequency_hz": [2.] * 4} for v in SPEEDS}}
        self.assertTrue(passing_report(reference, reference))
        for speed, key, value in (("0.3", "success_rate", .89), ("0.5", "frequency_hz", [2., 2., 2., 2.41]),
                                  ("0.5", "slip_mps", .041), ("0.5", "strides", [10, 10, 0, 10])):
            candidate = copy.deepcopy(reference)
            candidate["cases"][speed][key] = value
            self.assertEqual(passing_report(candidate, reference), key != "success_rate")

    def test_paired_start_rejects_swapped_rows_and_changed_dynamics(self):
        from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import PairedStart
        pair = PairedStart()
        sample = {"physical": torch.tensor([[.1], [.2]]), "friction": torch.tensor([[.65], [.32]])}
        pair.verify(sample, "eth")
        pair.verify(sample, "actor")
        self.assertEqual(pair.maximum_error, {"physical": 0., "friction": 0.})
        for key in sample:
            with self.assertRaisesRegex(AssertionError, key):
                pair.verify({**sample, key: sample[key].flip(0)}, "actor")

    def test_launch_gate_requires_improvement_without_speed_or_gait_regression(self):
        from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import launch_gate
        cases = {str(v): {"succeeded": 30, "fell": 0, "mean_peak_lateral_m": .5,
                          "slip_mps": .04, "strides": [10]*4, "support_samples": [10]*4,
                          "frequency_hz": [2.]*4} for v in SPEEDS}
        ref = {"cases": cases}
        candidate = copy.deepcopy(ref)
        candidate["cases"]["0.5"].update(succeeded=34, mean_peak_lateral_m=.44)
        self.assertTrue(all(launch_gate(candidate, ref).values()))
        for speed, key, bad in (("0.3","succeeded",29), ("0.6","fell",1), ("0.5","succeeded",33),
                                ("0.5","mean_peak_lateral_m",.46), ("0.5","slip_mps",.041)):
            impaired = copy.deepcopy(candidate)
            impaired["cases"][speed][key] = bad
            self.assertFalse(all(launch_gate(impaired, ref).values()))

    def test_pairing_solver_roundoff_does_not_relax_raw_coordinates(self):
        from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import PairedStart
        pair = PairedStart()
        start = {"qvel": torch.tensor([0.]), "solver_joint_acceleration": torch.tensor([700.])}
        pair.verify(start, "eth")
        repeated = {**start, "solver_joint_acceleration": torch.tensor([700.001])}
        pair.verify(repeated, "actor")
        with self.assertRaisesRegex(AssertionError, "qvel"):
            pair.verify({**repeated, "qvel": torch.tensor([.001])}, "actor")
        with self.assertRaisesRegex(ValueError, "absolute pairing"):
            pair.verify({**start, "solver_joint_acceleration": torch.tensor([700.005])}, "actor")
