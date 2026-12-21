# Copyright (c) 2026-2027 zh
"""内容：验证落足误差按事件汇总，以及空窗口在终端和 TensorBoard 的记录。"""

from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from agents.supermimic.logging import TrainingLogger
from agents.supermimic.metrics import MetricWindow
from src.tasks.locomotion.go2_supermimic.rl.a2_runner import A2SuperMimicRunner
from src.tasks.locomotion.go2_supermimic.rl.world_model import Go2WorldModel


class FpmLogTest(unittest.TestCase):
    def test_sample_weighted_and_empty_windows(self):
        runner = A2SuperMimicRunner.__new__(A2SuperMimicRunner)
        runner._gait_window = None
        runner.device = torch.device("cpu")
        window = MetricWindow(runner.device)
        iteration = 0
        with TemporaryDirectory() as directory:
            logger = TrainingLogger(directory)
            for batches, expected_count, expected_error in [
                ([], 0, None),
                ([(0, 0.)], 0, None),
                ([(2, .10), (0, 0.), (8, .30)], 10, .26),
                ([(1, 0.)], 1, 0.),
            ]:
                # 预热窗口也有迭代，但没有可用于监督的回放样本。
                iteration += 1
                window.add({"iteration": iteration, "control_enabled": 1})
                for count, error in batches:
                    iteration += 1
                    sample = SimpleNamespace(last_fpm_count=torch.tensor(count), last_fpm_error=torch.tensor(error))
                    window.add({"iteration": iteration, "control_enabled": 1, **Go2WorldModel.fpm_metrics(sample)})
                metrics = runner._read_metric_window(window)
                self.assertEqual(metrics["perception/fpm_touchdown_labels"], expected_count)
                self.assertFalse(any(key.endswith("_window_sum") for key in metrics))
                capture = StringIO()
                with redirect_stdout(capture):
                    logger.record(metrics)
                if expected_error is None:
                    self.assertNotIn("perception/fpm_xy_error_m", metrics)
                    self.assertNotIn("perception/fpm_xy_error_m", capture.getvalue())
                else:
                    self.assertAlmostEqual(metrics["perception/fpm_xy_error_m"], expected_error)
                    self.assertIn("perception/fpm_xy_error_m", capture.getvalue())
                self.assertIn("perception/fpm_touchdown_labels", capture.getvalue())
                window.clear()
            logger.close()
            events = EventAccumulator(directory).Reload()
            errors = events.Scalars("perception/fpm_xy_error_m")
            self.assertEqual([item.step for item in errors], [7, 9])
            self.assertAlmostEqual(errors[0].value, .26)
            self.assertEqual(errors[1].value, 0.)
            counts = events.Scalars("perception/fpm_touchdown_labels")
            self.assertEqual([item.value for item in counts], [0, 0, 10, 1])
