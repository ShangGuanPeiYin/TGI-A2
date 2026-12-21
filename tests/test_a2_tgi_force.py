# Copyright (c) 2026-2027 zh
"""A2 真实冲量标签的方向、分组、时间窗口和重置边界。"""

import unittest

import torch

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DIM
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter, _tgi_body_forces


class TgiForceTest(unittest.TestCase):
    def test_reorder_split_and_average(self):
        # 小腿与足球共用刚体，足受力必须且只能计一次。
        order = torch.tensor([2, 4, 6, 8, 1, 3, 5, 7, 0])
        foot = torch.zeros(2, 4, 4, 3)
        body = torch.zeros(2, 9, 4, 3)
        foot[:, 2, 0] = torch.tensor([4., 8., -400.])
        body[:, order[2]] = foot[:, 2]
        body[:, order[2], 1, 1] = 20.
        body[:, order[5], :, 0] = -10.
        body[:, order[8], 3, 2] = -100.
        expected = torch.zeros(2, 13, 3)
        expected[:, 2] = torch.tensor([-1., -2., 100.])
        expected[:, 6, 1] = -5.
        expected[:, 9, 0] = 10.
        expected[:, 12, 2] = 25.
        torch.testing.assert_close(_tgi_body_forces(foot, body, order), expected)

    def test_real_labels_and_reset(self):
        cfg = config_for_robot("a2")
        cfg.terrain.tgi = True
        cfg.env.num_envs = 2
        env = Go2TransitionAdapter(cfg, device="cpu")
        self.addCleanup(env.close)
        initial = env.reset()
        leg = env.raw_env.scene["leg_ground_contact"]
        self.assertEqual(leg.cfg.reduce, "maxforce")
        self.assertEqual(leg.data.force_history.shape[2], cfg.control.decimation)
        self.assertEqual(initial.context.shape, (2, CONTEXT_DIM + 39))
        self.assertTrue((initial.context[:, -39:] == 0).all())
        for _ in range(20):
            step = env.step(torch.zeros(2, 12))
            foot = env.raw_env.scene["feet_ground_contact"].data.force_history
            self.assertEqual(foot.shape, (2, 4, cfg.control.decimation, 3))
            labels = step.next_state.context[:, -39:].view(2, 13, 3)
            torch.testing.assert_close(labels[:, :4], -foot.mean(2))
            if labels[:, :4, 2].sum() > 1:
                break
        self.assertGreater(labels[:, :4, 2].sum().item(), 1.)
        torch.testing.assert_close(labels[:, 4:], torch.zeros_like(labels[:, 4:]))
        reset = env.reset(torch.tensor([0]))
        self.assertTrue((reset.context[0, -39:] == 0).all())
        torch.testing.assert_close(reset.context[1], step.next_state.context[1])
