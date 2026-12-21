# Copyright (c) 2026-2027 zh
"""验证停滞边界、想象价值掩码和 EMA 跳步。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import stall_step
from src.tasks.locomotion.go2_supermimic.rl.a2_runner import A2SuperMimicRunner
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_imagination import TGIData, grounded_returns
from src.tasks.locomotion.go2_supermimic.rl.runner import Go2SuperMimicRunner


class AlignmentTest(unittest.TestCase):
    def test_progress_boundary(self):
        zero = torch.zeros(5)
        anchor, ticks, stalled = stall_step(
            zero, zero + 149, torch.tensor([0., .08, .079, 0., 0.]),
            torch.tensor([250, 250, 250, 100, 250]), torch.tensor([.2, .2, -.18, .2, 0.]),
            .02, reverse=True)
        self.assertEqual(stalled.tolist(), [True, False, True, False, False])
        self.assertEqual(ticks.tolist(), [150, 0, 150, 0, 0])
        self.assertAlmostEqual(float(anchor[1]), .08)

    def test_stall_stops_bootstrap_and_critic_samples(self):
        r = torch.tensor([[1., 2., 900.]], requires_grad=True)
        value = torch.full((1, 4), 100.)
        d = torch.tensor([[0., 1., 0.]])
        reward, bootstrap, targets = grounded_returns(r, d, value, d.bool(), .5, 1.)
        (reward + bootstrap).sum().backward()
        torch.testing.assert_close(r.grad, torch.tensor([[1., .5, 0.]]))
        self.assertEqual(float(bootstrap), 0.)
        batch = SimpleNamespace(survivals=torch.tensor([[1., 1., 0., 0.]]), features=value[..., None])
        _, labels = TGIData.critic_samples(batch, targets)
        torch.testing.assert_close(labels, torch.tensor([2., 2.]))

    def test_skip_does_not_advance_ema(self):
        actor = torch.nn.Linear(1, 1, bias=False)
        actor.weight.data.fill_(2.)
        task = SimpleNamespace(cfg=SimpleNamespace(terrain=SimpleNamespace(tgi=True)))
        runner = A2SuperMimicRunner.__new__(A2SuperMimicRunner)
        runner.task, runner.actor, runner._ema = task, actor, {"weight": torch.zeros(1, 1)}
        with patch.object(Go2SuperMimicRunner, "improve_policy") as update:
            for frozen, skipped in ((False, True), (True, False), (False, False)):
                update.return_value = {"control_skipped": torch.tensor(skipped)}
                runner.improve_policy(freeze_actor=frozen)
                self.assertAlmostEqual(float(runner._ema["weight"]), 0. if frozen or skipped else .01)
