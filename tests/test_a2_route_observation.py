# Copyright (c) 2026-2027 zh
"""内容：验证路线横偏/航向观测与冻结 ETH、足点、雷达、导出和价值输入的边界。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_eth_training
from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import patch_coverage
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import POSE
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DIM
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import export_checkpoint
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner


@unittest.skipUnless("ETH_A2_CHECKPOINT" in os.environ, "Supply reference ETH weights")
class RouteObservationTest(unittest.TestCase):
    def test_live_imagined_and_exported_contract(self):
        cfg = config_for_eth_training(os.environ["ETH_A2_CHECKPOINT"])
        cfg.env.num_envs = 2
        cfg.algo.archive_size = 16
        with TemporaryDirectory() as directory:
            run = Path(directory)
            runner = make_go2_supermimic_runner(cfg, log_dir=run)
            self.addCleanup(runner.env.close)
            self.addCleanup(runner.close)
            runner.reset_collection()
            task = runner.task
            state = runner.current.detached_clone()
            spawn = state.context[:, CONTEXT_DIM]
            state.physical[:, POSE.start + 1] = spawn + torch.tensor([-.7, 2.7])
            state.physical[:, POSE.start + 2] = torch.tensor([torch.pi/2, -torch.pi/2])
            expected = torch.tensor([[-1., 0., -.7], [1., 0., 2.7]])
            frame = task.observe(state)
            self.assertEqual(frame.shape, (2, 259))
            torch.testing.assert_close(frame[:, 47:50], expected)
            critic = task.privileged(state)
            self.assertEqual(critic.shape, (2, 265))
            torch.testing.assert_close(critic[:, -3:], expected)
            task.cfg.experiment.route_tracking = False
            legacy = task.observe(state)
            task.cfg.experiment.route_tracking = True
            torch.testing.assert_close(legacy, torch.cat((frame[:, :47], frame[:, 50:]), -1))
            torch.testing.assert_close(patch_coverage(frame), patch_coverage(legacy))
            torch.testing.assert_close(runner.actor.eth_base(frame), runner.actor.eth_base(legacy))
            # 世界模型按下一时刻预测位姿生成新路线观测；回合初始 y 从该样本上下文继承。
            imagined, history, _, _, _, _ = runner.learner.imagination._step(
                runner.current, runner.history, task.prepare_imagination(runner.current))
            pose = imagined.physical[:, POSE]
            new_terms = torch.stack((-pose[:, 2].sin(), pose[:, 2].cos(),
                                     pose[:, 1] - runner.current.context[:, CONTEXT_DIM]), -1)
            torch.testing.assert_close(history[:, -1, 47:50], new_terms)
            path = run / "route.pt"
            runner.save(path)
            source = load_playback_source(path)
            restored = build_playback_policy(source, runner.env)
            torch.testing.assert_close(restored(history), runner.actor(history))
            outputs = export_checkpoint(path, run / "export")
            metadata = json.loads(outputs["metadata"].read_text())
            self.assertEqual(sum(i["width"] for i in metadata["observation_layout"]), 259)
            self.assertEqual(metadata["input_shape"], [None, 1295])
            torch.testing.assert_close(torch.jit.load(str(outputs["pt"]))(history.flatten(1)), restored(history))
