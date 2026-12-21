"""A predictor publication or rollback starts a fresh policy observation history."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from agents.supermimic.buffer import Replay
from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner


class PredictorHistoryTest(unittest.TestCase):
    def test_first_actor_update_after_publication_and_rollback(self):
        cfg = config_for_robot("a2")
        cfg.env.num_envs = 2
        cfg.algo.wm_hidden = (24, 24)
        cfg.algo.warmup_iterations = cfg.algo.critic_warmup_iterations = 0
        cfg.algo.wm_batch = cfg.algo.imag_batch = cfg.algo.archive_size = 16
        cfg.algo.wm_updates = cfg.algo.critic_epochs = 1
        cfg.algo.collect_steps = cfg.algo.horizon = 2
        work = self.enterContext(TemporaryDirectory())
        runner = make_go2_supermimic_runner(cfg, log_dir=work, device="cpu")
        self.addCleanup(runner.env.close)
        self.addCleanup(runner.close)
        predictor = runner.task.foothold_predictor
        start = sum(runner.task.observation_term_dims[:-4])
        centers = slice(start, start + 8)
        improve = runner.learner.improve
        expected = .375

        def publish(current_runner):
            if current_runner.iteration == 1:
                predictor.nominal_xy.fill_(expected)
                return True
            return False

        def checked_update(seed, **kwargs):
            self.assertTrue((seed.history[..., centers] == expected).all())
            return improve(seed, **kwargs)

        with patch("src.tasks.locomotion.go2_supermimic.rl.a2_footholds.fit_foothold_predictor",
                   side_effect=publish), patch.object(runner.learner, "improve", side_effect=checked_update) as actor:
            runner.learn(1)
            self.assertEqual(actor.call_count, 0)
            self.assertEqual(runner.replay.policy_size, 0)
            self.assertGreater(runner.replay.size, 0)
            self.assertGreater(runner.learner.model_updates.item(), 0)
            self.assertTrue((runner.history[..., centers] == expected).all())
            runner.learn(1)
            self.assertEqual(actor.call_count, 1)
            self.assertGreater(runner.learner.actor_updates.item(), 0)

            # Save a safe policy and induce two strikes using the actual guard.
            runner.iteration = runner.config.collapse_interval
            runner._guard_totals.copy_(torch.tensor([0., 0., 1.]))
            runner._collapse_guard({})
            expected = .625
            runner._safe_footholds["nominal_xy"].fill_(expected)
            for _ in range(2):
                runner._guard_totals.copy_(torch.tensor([1., 1., 1.]))
                metrics = {}
                runner._collapse_guard(metrics)
            self.assertEqual(metrics["guard/rollback"], 1)
            self.assertEqual(runner.replay.policy_size, 0)
            self.assertTrue((runner.history[..., centers] == expected).all())
            runner.learn(1)
            self.assertEqual(actor.call_count, 2)

    def test_policy_histories_across_multiple_ring_wraps_and_episode_resets(self):
        for mode in ("frames", "full"):
            with self.subTest(mode=mode):
                spec = SimpleNamespace(state_dim=1, memory_dim=1, context_dim=1, command_dim=1,
                                       action_dim=1, observation_dim=1, history_length=5)
                replay = Replay(spec, 2, 7, "cpu", mode, device_sampling=True)
                oracle = {}
                lanes = torch.arange(2)[:, None]
                for generation, count in enumerate((11, 3, 17)):
                    if generation:
                        replay.restart_policy_history()
                        self.assertEqual(replay.policy_size, 0)
                        self.assertEqual(replay.size, 7)
                        for device_indices in (True, False):
                            with self.assertRaisesRegex(RuntimeError, "No policy history"):
                                replay.sample_seeds(2, device_indices=device_indices)
                    history = None
                    for _ in range(count):
                        step = replay.clock
                        key = 2 * step + lanes
                        frame = (key + generation * 100).float()
                        if history is None:
                            history = frame[:, None].repeat(1, spec.history_length, 1)
                        else:
                            history = torch.cat((history[:, 1:], frame[:, None]), dim=1)
                            history[previous_done] = frame[previous_done, None]
                        for lane in range(2):
                            oracle[int(key[lane, 0])] = history[lane].clone()
                        state = TaskState(key.float(), frame, frame, frame)
                        previous_done = ((step + lanes[:, 0]) % 4 == 0)
                        result = SimpleNamespace(terminated=previous_done, truncated=torch.zeros_like(previous_done))
                        replay.add(state, history, frame, result)
                        for device_indices in (True, False):
                            seeds = replay.sample_seeds(32, device_indices=device_indices)
                            keys = seeds.state.physical[:, 0].int().tolist()
                            self.assertGreaterEqual(min(keys) // 2, replay.policy_start_clock)
                            torch.testing.assert_close(seeds.history, torch.stack([oracle[k] for k in keys]))
                replay.clear()
                self.assertEqual(replay.policy_size, 0)
                self.assertEqual(replay.policy_start_clock, 0)
                self.assertEqual(replay.policy_start_device.item(), 0)
