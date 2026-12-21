# Copyright (c) 2026-2027 zh
"""A2 官方 FPM 的冷启动、部署和改变动力学网络后的检查点一致性。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import export_checkpoint
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner


def make_runner(directory, width):
    cfg = config_for_robot("a2")
    cfg.env.num_envs = 2
    cfg.algo.wm_hidden = (width, width)
    cfg.algo.archive_size = 16
    return make_go2_supermimic_runner(cfg, log_dir=directory, device="cpu")


class OfficialFpmCheckpointTest(unittest.TestCase):
    def test_deployment_and_resized_dynamics(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            first = make_runner(root / "run", 24)
            self.addCleanup(first.env.close)
            self.addCleanup(first.close)
            inputs = torch.randn(7, 45)
            history = torch.randn(7, first.spec.history_length, first.spec.observation_dim)
            source_predictor = first.task.foothold_predictor
            bootstrap = source_predictor(inputs).detach()
            torch.testing.assert_close(bootstrap, source_predictor.nominal_xy.reshape(1, 8).expand(7, -1))
            startup_path = root / "run" / "bootstrap.pt"
            first.save(startup_path)
            startup_exports = export_checkpoint(startup_path, root / "bootstrap_export")
            startup_predictor = torch.jit.load(str(startup_exports["footholds"]))
            torch.testing.assert_close(startup_predictor(inputs), bootstrap)
            self.assertFalse(json.loads(startup_exports["metadata"].read_text())["foothold_predictor"]["ready"])
            source_predictor.normalized.in_mean.fill_(.125)
            source_predictor.normalized.in_std.fill_(.75)
            source_predictor.ready.fill_(True)
            expected = source_predictor(inputs).detach()
            self.assertFalse(torch.allclose(expected, bootstrap))
            checkpoint = root / "run" / "model.pt"
            first.save(checkpoint)
            exported = export_checkpoint(checkpoint, root / "export")
            scripted = torch.jit.load(str(exported["footholds"]))
            torch.testing.assert_close(scripted(inputs), expected)
            exported_actor = torch.jit.load(str(exported["pt"]))
            torch.testing.assert_close(exported_actor(history.flatten(1)), first.actor(history))
            info = json.loads(exported["metadata"].read_text())
            self.assertEqual(info["foothold_predictor"]["file"], exported["footholds"].name)
            self.assertTrue(info["foothold_predictor"]["ready"])
            self.assertEqual(info["observation_semantic_id"], first.spec.semantic_id)
            second = make_runner(root / "different", 40)
            self.addCleanup(second.env.close)
            self.addCleanup(second.close)
            second.load(checkpoint, continue_run=True)
            self.assertTrue(second.task.foothold_predictor.ready)
            torch.testing.assert_close(second.task.foothold_predictor(inputs), expected)
            source = load_playback_source(checkpoint)
            second.task.foothold_predictor.ready.fill_(False)
            policy = build_playback_policy(source, second.env)
            torch.testing.assert_close(second.task.foothold_predictor(inputs), expected)
            torch.testing.assert_close(policy(history), first.actor(history))
            source.checkpoint["spec"]["semantic_id"] = "a2_lidar_touchdown4_open_stair_v1"
            with self.assertRaisesRegex(ValueError, "observations use"):
                build_playback_policy(source, second.env)
            torch.save(source.checkpoint, checkpoint)
            with self.assertRaisesRegex(ValueError, "observations use"):
                second.load(checkpoint)
            with self.assertRaisesRegex(ValueError, "observations use"):
                export_checkpoint(checkpoint, root / "legacy_export")


if __name__ == "__main__":
    unittest.main()
