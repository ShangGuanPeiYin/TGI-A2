# Copyright (c) 2026-2027 zh
"""验证官方 FPM 真实采集帧、冻结排期、标准化及重置屏蔽。"""

from types import SimpleNamespace
import unittest

import torch

from agents.supermimic.buffer import Replay
from agents.supermimic.interfaces import AlgorithmSpec, TaskState, append_history
from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import FootholdPredictor
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, FOOT_CONTACT_FORCE, FEET
from src.tasks.locomotion.go2_supermimic.rl import a2_footholds


def make_replay(storage):
    spec = AlgorithmSpec(130, 1, 12, 256, 1, 0, 4, 0, "a2-test")
    lanes, steps, capacity = 8, 108, 48
    observed = torch.randn(steps, lanes, spec.observation_dim, generator=torch.Generator().manual_seed(18))
    time = torch.arange(steps)
    observed[:, :, 0] = time[:, None]
    observed[:, :, 1] = torch.arange(lanes)
    done = torch.zeros(steps, lanes, dtype=torch.bool)
    done[69, 0] = True
    done[74, 1] = True
    replay = Replay(spec, lanes, capacity, "cpu", history_storage=storage)
    history = observed[0, :, None].expand(-1, spec.history_length, -1)
    for t in range(steps):
        if t:
            history = torch.where(done[t-1, :, None, None], observed[t, :, None],
                                  append_history(history, observed[t]))
        state = TaskState.from_flat(torch.zeros(lanes, 134), (130, 4, 0, 0))
        state.physical[:, 0] = -999.
        state.physical[:, FEET] = t / 100.
        if t % 8 == 0:
            state.physical[:, CONTACT_FOUND] = 1.
            state.physical[:, FOOT_CONTACT_FORCE.start+2:FOOT_CONTACT_FORCE.stop:3] = -80.
            state.memory[:] = 1.
        replay.add(state, history, torch.zeros(lanes, 12),
                   SimpleNamespace(terminated=done[t], truncated=torch.zeros(lanes, dtype=torch.bool)))
    return replay, observed


def make_runner(replay):
    cfg = SimpleNamespace(fpm_samples=128, fpm_epochs=1, fpm_batch_size=64,
                          fpm_refit_iterations=20, fpm_bootstrap_iterations=5,
                          fpm_min_train_labels=2, fpm_min_validation_labels=2,
                          fpm_min_train_events=2, fpm_min_validation_events=1,
                          fpm_min_train_lanes=1, fpm_min_validation_lanes=1)
    predictor = FootholdPredictor(torch.ones(1, 4, 2) * .15)
    return SimpleNamespace(replay=replay, config=SimpleNamespace(collect_steps=8),
                           env=SimpleNamespace(cfg=SimpleNamespace(experiment=cfg)),
                           device=torch.device("cpu"), iteration=5,
                           model=SimpleNamespace(foothold_predictor=predictor, last_fpm_count=torch.tensor(0),
                                                 last_fpm_error=torch.tensor(0.)))


class FootholdReplayTest(unittest.TestCase):
    def test_noisy_input_matches_collected_frame_after_wrap_and_reset(self):
        for storage in ("frames", "full"):
            with self.subTest(storage=storage):
                replay, observed = make_replay(storage)
                train, val = a2_footholds._trajectory_dataset(replay, 16, replay.num_envs)
                self.assertTrue(set(train[0][:, 1].tolist()).isdisjoint(val[0][:, 1].tolist()))
                data = torch.cat((train[0], val[0]))
                time, row = data[:, :2].long().unbind(-1)
                self.assertEqual(time.min().item(), 60)
                self.assertEqual(time.max().item(), 75)
                torch.testing.assert_close(data, observed[time, row, :45].half().float(), rtol=0, atol=0)
                self.assertFalse(((row == 0) & (time >= 64) & (time <= 69)).any())
                self.assertFalse(((row == 1) & (time >= 72) & (time <= 74)).any())

    def test_schedule_bootstrap_fresh_fit_and_freeze(self):
        torch.manual_seed(71)
        replay, observed = make_replay("frames")
        runner = make_runner(replay)
        predictor = runner.model.foothold_predictor
        sample = observed[0, :, :45]
        a2_footholds.fit_foothold_predictor(runner)
        self.assertFalse(predictor.ready)
        self.assertEqual(torch.unique(predictor(sample)).numel(), 1)
        runner.iteration = 11
        a2_footholds.fit_foothold_predictor(runner)
        self.assertTrue(predictor.ready)
        self.assertTrue(runner.last_fpm_report["published"])
        for split in ("train", "validation"):
            for key, threshold in runner.last_fpm_report["limits"][split].items():
                self.assertGreaterEqual(min(runner.last_fpm_report[split][key]), threshold)
        self.assertTrue(torch.isfinite(torch.tensor(runner.last_fpm_report["validation_xy_error_m"])).all())
        self.assertGreater(runner.model.last_fpm_count, 0)
        self.assertTrue(torch.isfinite(runner.model.last_fpm_error))
        self.assertGreater(predictor.normalized.in_mean[0], 60)
        self.assertTrue((predictor.normalized.in_std > 0.).all())
        frozen = {k: v.clone() for k, v in predictor.state_dict().items()}
        runner.iteration += 1
        a2_footholds.fit_foothold_predictor(runner)
        for k, v in predictor.state_dict().items():
            torch.testing.assert_close(v, frozen[k], rtol=0., atol=0.)
        new = FootholdPredictor(torch.zeros(1, 4, 2))
        new.load_state_dict(frozen)
        torch.testing.assert_close(new(sample), predictor(sample))

    def test_one_missing_validation_foot_keeps_existing_model(self):
        replay, _ = make_replay("frames")
        runner = make_runner(replay)
        runner.iteration = 11
        self.assertTrue(a2_footholds.fit_foothold_predictor(runner))
        predictor = runner.model.foothold_predictor
        old = {key: value.clone() for key, value in predictor.state_dict().items()}
        val_rows = torch.randperm(8, generator=torch.Generator().manual_seed(108))[6:]
        replay.states.memory[:, val_rows, 3] = 0.
        runner.iteration += 20
        torch.manual_seed(108)
        self.assertFalse(a2_footholds.fit_foothold_predictor(runner))
        report = runner.last_fpm_report
        self.assertIsNone(report["validation_xy_error_m"])
        self.assertEqual(report["validation"]["labels"][3], 0)
        self.assertGreater(min(report["validation"]["labels"][:3]), 2)
        self.assertGreater(min(report["train"]["labels"]), 2)
        for key, value in predictor.state_dict().items():
            torch.testing.assert_close(old[key], value, rtol=0, atol=0)

    def test_repeated_decisions_do_not_inflate_touchdown_events(self):
        replay, _ = make_replay("frames")
        runner = make_runner(replay)
        train_lane = torch.randperm(8, generator=torch.Generator().manual_seed(108))[0]
        train_rows = torch.randperm(8, generator=torch.Generator().manual_seed(108))[:6]
        replay.states.memory[:, train_rows, 3] = 0.
        # 80 是真实下一承重，100/101 已超出最晚起点 75 对第一事件的选择；
        # 同一环境中的多个有效决策都指向时刻80。
        replay.states.memory[80 % replay.capacity, train_lane, 3] = 1.
        replay.states.memory[100 % replay.capacity, train_lane, 3] = 1.
        torch.manual_seed(108)
        runner.iteration = 11
        self.assertFalse(a2_footholds.fit_foothold_predictor(runner))
        self.assertFalse(runner.model.foothold_predictor.ready)
        coverage = runner.last_fpm_report["train"]
        self.assertGreater(coverage["labels"][3], 2)
        self.assertEqual(coverage["events"][3], 1)
        self.assertEqual(coverage["lanes"][3], 1)
