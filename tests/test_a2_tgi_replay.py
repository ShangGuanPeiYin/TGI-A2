# Copyright (c) 2026-2027 zh
"""TGI 的真实终态、分向采样与接触梯度。"""
from types import SimpleNamespace
import unittest

import torch

from agents.supermimic.interfaces import TaskState
from agents.supermimic.tgi import ImpulseWorldModel, SuccessWindow
from src.tasks.locomotion.go2_supermimic.rl.a2_runner import A2SuperMimicRunner


class TgiReplayTest(unittest.TestCase):
    def test_terminal_contact_not_reset(self):
        states = TaskState.from_flat(torch.zeros(4, 1, 4), (1, 1, 1, 1))
        rows, starts = torch.tensor([0]), torch.tensor([3])
        replay = SimpleNamespace(states=states, actions=torch.zeros(4, 1, 12), capacity=4,
                                 done=torch.tensor([[True], [False], [False], [False]]),
                                 terminated=torch.tensor([[True], [False], [False], [False]]),
                                 sample_window_indices=lambda n, h: (rows, starts))
        finals = states.data.clone()
        finals[0, 0, -1] = 700.
        runner = SimpleNamespace(config=SimpleNamespace(wm_batch=1, wm_window=3),
                                 task=SimpleNamespace(cfg=SimpleNamespace(terrain=SimpleNamespace(tgi=True))),
                                 replay=replay, device="cpu", _final_states=finals)
        window = A2SuperMimicRunner._model_batch(runner)
        self.assertEqual(window.valid.tolist(), [[True, True, False]])
        self.assertEqual(window.targets.context[0, 1].item(), 700.)

    def test_guided_sampler(self):
        w = SuccessWindow(((0, 2, 1), (0, 2, 1)), 3, "cpu")
        w.record(torch.zeros(22, dtype=torch.long), torch.arange(22) >= 6)
        self.assertEqual(w.outcomes[0].sum(), 16.)
        self.assertEqual(w.decay[0, 2, 0], .25)
        self.assertEqual(w.decay[0, 1, 0], .0625)
        prior = torch.tensor([[.6, .6, 1.], [.0, 1., 1.]])
        cdf = w.distribution(prior)
        self.assertTrue(.3 <= cdf[0, 0] < .6)
        self.assertEqual(cdf[0, 1], cdf[0, 0])
        torch.testing.assert_close(cdf[1], prior[1])

    def test_impulse_gate_cone_and_gradient(self):
        wm = ImpulseWorldModel(1, 1, (32,), torch.ones(13, 12))
        p, q, x = torch.zeros(1, 3), torch.zeros(1, 12), torch.zeros(1, 1)
        S = (p, torch.eye(3)[None], p, p, q, q)
        phi = torch.linspace(-.01, .3, 13)[None].requires_grad_()
        n = torch.zeros(1, 13, 3)
        n[..., 2] = 1.
        geo = dict(x=n, n=n, phi=phi, org=n[:, :12], ax=n[:, :12])
        with torch.no_grad():
            wm.net[-1].bias[38:88:4] = 3.
            wm.net[-1].bias[88:] = .1
        S1, _, force, prob = wm.step_full(S, x, q, q, x, geo)
        self.assertTrue((force[..., :2].norm(dim=-1) <= force[..., 2]).all())
        self.assertLess(prob[0, -1], 1e-8)
        S1[0].sum().backward()
        self.assertLess(phi.grad[0, 0], 0.)
