# Copyright (c) 2026-2027 zh
"""内容：用原始检查点复核 ETH 控制帧、实际关节目标、权重冻结和独立导出。
用法：
    ETH_A2_CHECKPOINT=/path/to/model_2000.pt PYTHONPATH=. python -m unittest discover -s tests -p test_a2_eth_residual_policy.py
"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.nn.functional as F

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import configure_eth_course
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import JOINT_NAMES, PREVIOUS_ACTION
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import export_checkpoint
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner


@unittest.skipUnless("ETH_A2_CHECKPOINT" in os.environ, "Supply the reference ETH checkpoint for equivalence tests")
class EthResidualPolicyTest(unittest.TestCase):
    def test_reference_actions_freeze_and_self_contained_checkpoint(self):
        cfg = config_for_robot("a2")
        configure_eth_course(cfg)
        cfg.env.num_envs = 2
        cfg.algo.archive_size = 16
        cfg.experiment.eth_checkpoint = os.environ["ETH_A2_CHECKPOINT"]
        cfg.experiment.eth_residual = True
        weights = torch.load(cfg.experiment.eth_checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runner = make_go2_supermimic_runner(cfg, log_dir=root)
            self.addCleanup(runner.env.close)
            self.addCleanup(runner.close)
            act = runner.env.raw_env.action_manager.get_term("joint_pos")
            self.assertEqual(tuple(act.target_names), JOINT_NAMES)
            self.assertEqual(tuple(runner.env.robot.joint_names), JOINT_NAMES)
            self.assertAlmostEqual(runner.env.step_dt, .02)
            self.assertEqual(list(cfg.control.stiffness.values()), [100., 100., 150.])
            self.assertEqual(list(cfg.control.damping.values()), [4., 4., 6.])
            torch.testing.assert_close(act.scale, torch.full_like(act.scale, .25))
            default = torch.tensor([-.1, .9, -1.8, .1, .9, -1.8, -.1, .9, -1.8, .1, .9, -1.8])
            torch.testing.assert_close(act.offset[0], default)
            torch.manual_seed(2026)
            frame = torch.randn(128, runner.spec.observation_dim)
            history = torch.randn(128, runner.spec.history_length, runner.spec.observation_dim)
            history[:, -1] = frame
            # 按参考 ETH 观测顺序独立组装；参考输出直接由原权重计算。
            raw = torch.cat((frame[:, :3], frame[:, 3:6], frame[:, 42:45], frame[:, 6:18],
                             frame[:, 18:30], frame[:, 30:42]), -1)
            values = ((raw - weights["obs_normalizer._mean"]) / weights["obs_normalizer._std"].clamp_min(1e-5)).clamp(-5, 5)
            for index in (0, 2, 4, 6):
                values = F.linear(values, weights[f"mlp.{index}.weight"], weights[f"mlp.{index}.bias"])
                if index < 6:
                    values = F.elu(values)
            baseline = runner.actor(history).detach()
            torch.testing.assert_close(default + .25 * baseline, default + .25 * values, rtol=0., atol=1e-5)
            # 新分支可学习；反向穿过冻结基座输入，同时其参数和输出始终不变。
            optimizer = runner.learner.actor_optimizer
            optimizer.zero_grad(set_to_none=True)
            runner.actor(history).sum(-1).mean().backward()
            optimizer.step()
            self.assertTrue(all(not value.requires_grad and value.grad is None for value in runner.actor.eth_base.parameters()))
            torch.testing.assert_close(runner.actor.eth_action(history), baseline, rtol=0., atol=0.)
            action = runner.actor(history).detach()
            self.assertFalse(torch.equal(action, baseline))
            self.assertLessEqual(float((action - baseline).abs().max() * .25), .100001)
            # 实际采集噪声主动覆盖两侧饱和区，零噪声对照仍与原动作逐位相同。
            noise = torch.zeros_like(action)
            noise[1::2] = 10. * torch.where(torch.arange(12) % 2 == 0, 1., -1.)
            applied = runner._add_exploration(action, noise, history[:, -1])
            torch.testing.assert_close(applied[::2], action[::2], rtol=0., atol=0.)
            expected_noisy = noise[1::2].sign() * .1
            torch.testing.assert_close(.25 * (applied - baseline)[1::2], expected_noisy, atol=1e-6, rtol=0.)
            # 同一真实控制步的决策、执行器、奖励、回放和上一动作应完全一致。
            runner.reset_collection()
            decision = runner.history[:, -1].clone()
            simulated_base = runner.actor.eth_base(decision)
            before_action = runner.actor(runner.history).detach()
            runner._fixed_collection_mask[:] = torch.tensor([True, False])
            runner.config.action_noise = 100.
            runner.collect(1)
            applied = act.raw_action.clone()
            torch.testing.assert_close(applied[0], before_action[0], rtol=0., atol=0.)
            self.assertLessEqual(float(((applied - simulated_base) * .25).abs().max()), .100001)
            torch.testing.assert_close(applied, runner.replay.actions[0].float())
            torch.testing.assert_close(applied, runner.current.memory[:, PREVIOUS_ACTION])
            penalty = ((applied - simulated_base) / .4).square().mean()
            torch.testing.assert_close(runner.env.last_metrics["reward/residual_magnitude"], penalty)
            # 世界模型展开也使用产生动作的同一最新帧，不从物理状态重新采噪。
            imagined_history = runner.history.clone()
            imagined_history[:, -1, 18:30] += 2.
            state = runner.current
            ground = runner.task.prepare_imagination(state)
            imagined, _, reward, failure, _, _ = runner.learner.imagination._step(state, imagined_history, ground)
            imagined_action = runner.actor(imagined_history)
            terms = runner.task.reward_terms(state, imagined_action, imagined, failure, imagined_history[:, -1])
            torch.testing.assert_close(terms["residual_magnitude"],
                                       (runner.actor.residual_action(imagined_history) / .4).square().mean(-1))
            expected = runner.task.dt * sum(getattr(cfg.reward.scales, name) * val for name, val in terms.items())
            torch.testing.assert_close(reward, expected)
            action = runner.actor(history).detach()
            path = root / "model.pt"
            runner.save(path)
            source = load_playback_source(path)
            source.cfg.experiment.eth_checkpoint = "/missing/eth_source.pt"
            deployed = build_playback_policy(source, runner.env)
            torch.testing.assert_close(deployed(history), action)
            outputs = export_checkpoint(path, root / "export")
            scripted = torch.jit.load(str(outputs["pt"]))
            torch.testing.assert_close(scripted(history.flatten(1)), action)
            cfg.experiment.eth_checkpoint = "/missing/eth_source.pt"
            resumed = make_go2_supermimic_runner(cfg, initialize_eth=False)
            self.addCleanup(resumed.env.close)
            self.addCleanup(resumed.close)
            resumed.load(path, continue_run=True)
            torch.testing.assert_close(resumed.actor(history), action)
