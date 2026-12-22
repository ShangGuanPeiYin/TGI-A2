# Copyright (c) 2026-2027 zh
"""A2 TGI 触地截断、镜像、雷达时钟和完整策略梯度的 CPU 验证。"""

from types import SimpleNamespace
import unittest

import torch

from agents.supermimic.buffer import Seed
from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import ELAPSED_TIME
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_imagination import (
    TGIImagination, explore, grounded_returns, mirror_history, mirror_joints, scan_groups, touchdown_event,
)


class ImaginationTests(unittest.TestCase):
    def test_residual_noise(self):
        actor = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(5 * 259, 12, bias=False))
        actor.corrected_base = lambda history: history[:, -1, :12]
        actor.residual_fraction = lambda history: torch.tensor([[.06], [.06 * .28], [1.]])
        actor.residual_limit = .88
        action, logp = explore(actor, torch.zeros(3, 5, 259), torch.full((3, 12), 5.))
        torch.testing.assert_close(action[:, 0], .88 * torch.tensor([.06, .06 * .28, 1.]))
        torch.testing.assert_close(logp, torch.full((3,), -150.))

    def test_cut_bootstrap_keeps_critic_gradient_and_full_lambda(self):
        reward = torch.tensor([[1., 2., 3.], [1., 2., 3.]], requires_grad=True)
        value = torch.tensor([[0., 8., 4., 2.], [0., 8., 4., 2.]], requires_grad=True)
        event = torch.tensor([[True, False, False], [False, False, False]])
        d = torch.tensor([[.25, 0., 0.], [.25, 0., 0.]])
        r, b, targets = grounded_returns(reward, d, value, event, .5, .5)
        torch.testing.assert_close(r + b, torch.tensor([4., 2.5]))
        torch.testing.assert_close(targets, torch.tensor([[3.25, 4., 4.]] * 2))
        self.assertFalse(targets.requires_grad)
        (r + b).sum().backward()
        torch.testing.assert_close(reward.grad, torch.tensor([[1., 0., 0.], [1., .375, .1875]]))
        torch.testing.assert_close(value.grad, torch.tensor([[0., .375, 0., 0.], [0., 0., 0., .09375]]))

    def test_touchdown_threshold(self):
        old = torch.zeros(4, 4)
        old[1, 3] = 1.
        current = torch.zeros_like(old)
        current[:, 3] = torch.tensor([1., 1., .31, .3])
        unsupported = torch.ones_like(old)
        unsupported[0, 3] = .1
        self.assertEqual(touchdown_event(old, current, unsupported).tolist(), [False, False, True, False])

    def test_reflection_preserves_trot_and_patch_order(self):
        x = torch.arange(259.).expand(2, 5, 259)
        m = mirror_history(x)
        torch.testing.assert_close(mirror_history(m), x)
        self.assertEqual(m[0, -1, 6:9].tolist(), [-9., 10., 11.])
        self.assertEqual(m[0, -1, 42:52].tolist(), [42., -43., -44., -45., -46., -47., 48., -49., 52., -53.])
        self.assertEqual(m[0, -1, 58:63].tolist(), [87., 86., 85., 84., 83.])
        self.assertEqual(m[0, -1, 158:163].tolist(), [187., 186., 185., 184., 183.])
        self.assertEqual(mirror_joints(torch.arange(12.))[-3:].tolist(), [-6., 7., 8.])

    def test_rollout_refreshes_async_scans_and_backpropagates(self):
        # 混合五种时钟，三十二步中最后一次到期扫描仍进入策略输入。
        state = TaskState(torch.zeros(5, 130), torch.zeros(5, 371), torch.zeros(5, 3), torch.zeros(5, 1))
        state.memory[:, ELAPSED_TIME] = torch.arange(5) * .02
        groups = scan_groups(state, .02)
        self.assertEqual([g.item() for g in groups], [0, 4, 3, 2, 1])
        seed = Seed(state, torch.zeros(5, 5, 259))
        cfg = SimpleNamespace(compile_imagination=False, horizon=32, gamma=.99, lam=.95)
        task = SimpleNamespace(dt=.02, map_memory=slice(42, 362), stall_memory=slice(362, 365), spec=SimpleNamespace(observation_dim=259),
                               cfg=SimpleNamespace(terrain=SimpleNamespace(trot_course=True, tgi=True),
                                                   env=SimpleNamespace(episode_length_s=72.),
                                                   reward=SimpleNamespace(scales=SimpleNamespace(r=1.))))
        task.privileged = lambda s: s.physical[:, :1]
        task.soft_termination = lambda s: s.physical[:, 0] * 0
        task.reward_terms = lambda s, a, p, d, frame: {"r": a[:, 0]}
        task.observe = lambda s, noisy: torch.cat((s.physical[:, :1], s.memory[:, 42:300]), -1)
        refreshes = []

        def capture(s, ids):
            refreshes.append(ids.item())
            x = s.memory[:, task.map_memory].detach().clone()
            x[ids, :300] = 1.
            return x

        def transition(s, a):
            p = s.physical.clone()
            p[:, 0] = a[:, 0]
            p[:, CONTACT_FOUND] = 1.
            memory = s.memory.clone()
            memory[:, ELAPSED_TIME] += .02
            return TaskState(p, memory, s.command, s.context), torch.ones_like(p[:, CONTACT_FOUND]), p.new_ones(len(p))

        actor = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(5 * 259, 12))
        actor.corrected_base = lambda history: history[:, -1, :12] * 0
        actor.residual_fraction = lambda history: history.new_ones(len(history), 1)
        actor.residual_limit = 2.
        kernel = TGIImagination(task, actor, SimpleNamespace(transition=transition), lambda x: x.squeeze(-1), cfg)
        kernel.lidar = SimpleNamespace(capture=capture)
        data = kernel.rollout(seed)
        self.assertEqual(refreshes, [4, 3, 2, 1, 0] * 6 + [4])
        self.assertEqual(data.extra_metrics()["tgi/event_share"].item(), 1 / 32)
        self.assertGreater(data.extra_metrics()["tgi/scan_coverage"].item(), .8)
        self.assertEqual(kernel.lambda_returns(data).shape, (5, 32))
        self.assertFalse(data.targets.requires_grad)
        data.objective.mean().backward()
        self.assertTrue(torch.isfinite(actor[1].weight.grad).all())
        self.assertGreater(float(actor[1].weight.grad.norm()), 0.)
        self.assertTrue((seed.state.memory[:, 42:362] == 0.).all())
