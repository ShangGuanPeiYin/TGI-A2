# Copyright (c) 2026-2027 zh
"""验证旧扫描相位分组、V2 快照跨刷新边界和终态自举。"""
import unittest
from types import SimpleNamespace

import torch

from agents.supermimic.buffer import Seed
from agents.supermimic.interfaces import TaskState
from agents.supermimic.imagine import Imagination
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import ELAPSED_TIME
from src.tasks.locomotion.go2_supermimic.rl.a2_scan_learner import A2ScanLearner


class ScanDeadlineTest(unittest.TestCase):
    def test_unaligned_seeds_bootstrap_at_next_scan(self):
        task = Go2ReferenceTaskModel.__new__(Go2ReferenceTaskModel)
        task.cfg = SimpleNamespace(terrain=SimpleNamespace(course_v2=False))
        task.dt = .02
        task.map_memory = slice(42, 362)
        memory = torch.zeros(6, 366)
        memory[:, ELAPSED_TIME] = torch.tensor([1.08, 1.04, 1.0, 1.02, 1.06, 1.04])
        memory[:, task.map_memory.stop - 1] = 1.
        fields = torch.zeros(6, 1)
        state = TaskState(fields, memory, fields, fields)
        seed = Seed(state, torch.arange(6).reshape(6, 1, 1))
        learner = A2ScanLearner.__new__(A2ScanLearner)
        learner.task, learner.config = task, SimpleNamespace(horizon=8)
        learner.execution = SimpleNamespace(imag_microbatch=1)
        cases = [(int(part.history.item()), horizon) for part, horizon in learner._imagination_batches(seed)]
        self.assertEqual(sorted(cases), list(enumerate([1, 3, 5, 4, 2, 3])))
        task.cfg.terrain.course_v2 = True
        self.assertEqual([h for _, h in learner._imagination_batches(seed)], [8] * 6)

    def test_short_returns_bootstrap_at_endpoint(self):
        cfg = SimpleNamespace(gamma=.5, lam=1., horizon=8)
        kernel = SimpleNamespace(config=cfg, critic=lambda tensor: tensor.squeeze(-1))
        for horizon in (1, 5):
            features = torch.zeros(2, horizon + 1, 1)
            features[:, -1] = 4.
            data = SimpleNamespace(features=features, rewards=torch.ones(2, horizon),
                                   survivals=torch.ones(2, horizon + 1))
            targets = Imagination._lambda_returns(kernel, data)
            self.assertEqual(targets.shape, (2, horizon))
            self.assertAlmostEqual(float(targets[0, 0]), 2 + 2 * .5 ** horizon)
