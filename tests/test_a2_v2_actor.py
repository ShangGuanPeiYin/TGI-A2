# Copyright (c) 2026-2027 zh
"""内容：在同一批历史上验证 A2 路线策略的连续迁移、分关节探索与部署恢复。"""

from dataclasses import asdict
from types import SimpleNamespace
import unittest

import torch

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.interfaces import AlgorithmSpec
from src.tasks.locomotion.go2_supermimic.rl.a2_runner import A2SuperMimicRunner
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor
from src.tasks.locomotion.go2_supermimic.rl.eth_policy import EthBase, EthRouteActor


class V2ActorTest(unittest.TestCase):
    def test_migrate_and_restore_progress(self):
        torch.manual_seed(17)
        spec = AlgorithmSpec(130, 88, 12, 259, 265, 88, 366, 3, "a2_route")
        cfg = SuperMimicConfig(schedule_start=30000)
        actor = EthRouteActor(spec, cfg, EthBase(), 1.)
        actor.cruise_scale.fill_(.98)
        with torch.no_grad():
            actor.actor.network[-1].bias.copy_(torch.linspace(-3., 3., 12))
        history = torch.randn(32, 5, 259)
        frame = history[:, -1]
        frame[:, 42:45] = torch.tensor([.3, 0., 0.])
        frame[:, 47:50] = torch.tensor([0., 1., 0.])
        base = actor.eth_base(frame)
        legacy_frame = frame.clone()
        legacy_frame[:, 42] *= 1.12
        correction = (actor.eth_base(legacy_frame) - base).clamp(-.4, .4)
        learned = actor.moe_action(history).tanh()
        original = base + (.4 * learned + correction).clamp(-.4, .4)
        actor.enable_v2()
        torch.testing.assert_close(actor(history), original, rtol=0., atol=0.)

        task = SimpleNamespace(cfg=SimpleNamespace(experiment=SimpleNamespace(eth_residual=True)))
        runner = SimpleNamespace(actor=actor, task=task)
        for elapsed in (1, 500, 1000):
            actor.set_v2_progress(elapsed)
            action = actor(history)
            center = actor.corrected_base(frame)
            self.assertTrue(torch.isfinite(action).all())
            self.assertTrue(((action - center).abs() <= actor.residual_limit + 1.e-6).all())
            noise = 20. * torch.sign(learned)
            noisy = A2SuperMimicRunner._add_exploration(runner, action, noise, frame)
            torch.testing.assert_close(noisy - center, noise.sign() * actor.residual_limit)
            saved = dict(spec=asdict(spec), config=asdict(cfg), iteration=30000 + elapsed,
                         actor=actor.state_dict())
            deployed, _ = checkpoint_actor(saved)
            torch.testing.assert_close(torch.jit.script(deployed)(history.flatten(1)), action)
        target = torch.tensor([.18, .35, .40] * 4)
        torch.testing.assert_close(actor.residual_limit * .25, target)
        torch.testing.assert_close(action, base + learned * target / .25)

    def test_v5_cadence_control_history_and_exploration(self):
        spec = AlgorithmSpec(130, 88, 12, 259, 265, 88, 368, 3, "a2_route")
        cfg = SuperMimicConfig(schedule_start=85000)
        actor = EthRouteActor(spec, cfg, EthBase(), 1.)
        actor.set_v2_progress(1000, v3=True)
        with torch.no_grad():
            actor.actor.network[-1].bias.fill_(1.)
        history = torch.zeros(5, 5, 259)
        history[:, :, 42] = .5
        history[:, :, -201:-101] = -.4
        history[1:, :, -101:-1] = 1.
        history[0, :, -201] = 1.
        history[2, 0, -201] = -.2
        history[3, -1, -201] = -.355
        history[4, -1, 3] = -.25
        frame = history[:, -1]
        saved = dict(spec=asdict(spec), config=asdict(cfg), iteration=85000, actor=actor.state_dict(),
                     a2_v3=True, a2_v4=True)
        legacy = checkpoint_actor(saved)[0]
        original = checkpoint_actor({**saved, "a2_v5": True})[0]
        self.assertAlmostEqual(original.residual_fraction(history)[0].item(), .06)
        deployed = checkpoint_actor({**saved, "a2_v5": True, "a2_v5_full": True})[0]
        partial = history[4:5].clone()
        partial[:, -1, 3] = .15
        self.assertAlmostEqual(original.residual_fraction(partial).item(), .06)
        self.assertAlmostEqual(deployed.residual_fraction(partial).item(), .53, places=6)
        self.assertFalse(legacy.cadence_control)
        self.assertTrue(deployed.cadence_control)
        fraction = torch.tensor([[1.], [.06], [1.], [.53], [1.]])
        torch.testing.assert_close(deployed.residual_fraction(history), fraction)
        # 末帧失明但历史有高差时不收紧，平地漏帧时不误放大；整窗仅一格时不能判定平地。
        masked = history.clone()
        masked[:, 1:, -101:-1] = 0.
        masked[0, :, -101] = 1.
        torch.testing.assert_close(deployed.residual_fraction(masked)[:3], torch.tensor([[1.], [.06], [1.]]))
        torch.testing.assert_close(deployed.residual_action(history), legacy.residual_action(history) * fraction)
        torch.testing.assert_close(deployed._route_frame(frame, 1.)[:2, 42], torch.tensor([.535, .535]))
        torch.testing.assert_close(torch.jit.script(deployed)(history.flatten(1)), deployed(history))
        task = SimpleNamespace(cfg=SimpleNamespace(experiment=SimpleNamespace(eth_residual=True)))
        runner = SimpleNamespace(actor=deployed, task=task, history=history)
        base = deployed.corrected_base(frame)
        for noise in (torch.full_like(base, .1), torch.full_like(base, -20.)):
            applied = A2SuperMimicRunner._add_exploration(runner, base, noise, frame)
            expected = noise.clamp(-deployed.residual_limit, deployed.residual_limit) * fraction
            torch.testing.assert_close(applied - base, expected)
