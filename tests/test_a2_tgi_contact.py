# Copyright (c) 2026-2027 zh
"""TGI 接触残差、摩擦锥、历史归一化及旧权重迁移。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from agents.supermimic.buffer import Window
from agents.supermimic.interfaces import TaskState
from agents.supermimic.optim import MuonAdam
from agents.supermimic.tgi import ImpulseWorldModel
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, FOOT_CONTACT_FORCE, LEG_CONTACT_FORCE
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_model import A2ImpulseModel


def model():
    geometry = SimpleNamespace(terrain_dim=1, mask=torch.ones(13, 12))
    task = SimpleNamespace(tgi_geometry=geometry, foothold_predictor=torch.nn.Identity())
    return A2ImpulseModel(task, (16, 16))


class TgiContactTest(unittest.TestCase):
    def test_tangent_cone_and_vertical_edge(self):
        normal = torch.tensor([[[0., 0., 1.], [-1., 0., 0.], [0., 0., -1.], [.6, 0., .8]]])
        mu = torch.tensor([.3, 1.5, .5, 1.]).reshape(1, 4, 1)
        tangent = torch.full((1, 4, 2), 1., requires_grad=True)
        force = ImpulseWorldModel._force(torch.eye(3)[None], normal, torch.ones(1, 4), tangent, mu)
        torch.testing.assert_close((force * normal).sum(-1), torch.ones(1, 4))
        friction = (force - normal).norm(dim=-1)
        torch.testing.assert_close(friction, mu.squeeze(-1) * torch.tanh(tangent.norm(dim=-1)))
        self.assertGreater(force[0, 1, 2].item(), 0.)
        force[0, 1, 2].backward()
        self.assertGreater(tangent.grad[0, 1, 0].abs().item(), 0.)

    def test_contact_residual_does_not_change_impulse(self):
        wm = model()
        p, q = torch.zeros(1, 3), torch.zeros(1, 12)
        S = (p, torch.eye(3)[None], p, p, q, q)
        n = torch.zeros(1, 13, 3)
        n[..., 2] = 1.
        geo = dict(x=n, n=n, phi=torch.zeros(1, 13), org=n[:, :12], ax=n[:, :12], mu=torch.ones(1, 13, 1))
        args = S, p[:, :1], q, q, torch.zeros(1, 65), geo
        base = wm._contact_step(*args)
        torch.testing.assert_close(base[4], base[1][:, :4])
        with torch.no_grad():
            wm.net[-1].bias[wm.motion_width] = -8.
            wm.net[-1].bias[-1] = 1.
        S1, mean, load, logits, end, peak = wm._contact_step(*args)
        torch.testing.assert_close(S1, base[0])
        torch.testing.assert_close(mean, base[1])
        torch.testing.assert_close(load, base[2])
        self.assertLess(logits[0, 0].sigmoid().item(), .001)
        self.assertLess(end[0, 0].norm().item(), .1)
        torch.testing.assert_close(peak, base[5] + 100., atol=0, rtol=0)
        (peak.sum() + end.sum()).backward()
        self.assertTrue(torch.isfinite(wm.net[-1].bias.grad).all())
        self.assertTrue((wm.net[-1].bias.grad[[wm.motion_width, -1]] != 0).all())

    def test_end_contact_and_leg_loss_use_physical_labels(self):
        # 末子步 2 N、整拍均值 0.5 N。平均力分类为无载，末拍监督仍然要识别触地。
        wm = model()
        p, q = torch.zeros(1, 3), torch.zeros(1, 12)
        S = (p, torch.eye(3)[None], p, p, q, q)
        n = torch.zeros(1, 13, 3)
        n[..., 2] = 1.
        wm.geometry.state = lambda state: S
        wm.geometry.context = lambda state, s: dict(tf=p[:, :1], geo=dict(
            x=n, n=n, phi=torch.zeros(1, 13), org=n[:, :12], ax=n[:, :12]))
        wm.geometry.scale = 1.
        wm.task.default_joint_pos = q[0]
        target = TaskState(torch.zeros(1, 1, 130), torch.zeros(1, 1, 42),
                           torch.zeros(1, 1, 3), torch.zeros(1, 1, 126))
        target.context[..., -37] = .5
        target.physical[..., CONTACT_FOUND.start] = 1.
        target.physical[..., FOOT_CONTACT_FORCE.start + 2] = -2.
        target.physical[..., LEG_CONTACT_FORCE] = 120.
        valid = torch.ones(1, 1, dtype=torch.bool)
        window = Window(target.index((slice(None), 0)), q[:, None], target, valid, ~valid)
        wm._loss(window).backward()
        residual = wm.net[-1].bias.grad[wm.motion_width:]
        self.assertLess(residual[0].item(), 0.)
        self.assertGreater(residual[4].item(), 0.)
        self.assertLess(residual[-1].item(), 0.)
        self.assertTrue(torch.isfinite(wm.last_errors).all())

    def test_norm_keeps_learning(self):
        wm = model()
        norms = (wm.in_norm, wm.out_norm)
        for norm in norms:
            norm.count.fill_(200001104)
        wm.apply_statistics([norm.prepare_update(torch.ones(64, len(norm.mean))) for norm in norms])
        for norm in norms:
            self.assertEqual(float(norm.count), 2e8)
            self.assertTrue((norm.mean > 0).all())

    def test_migrate_weights_and_adam(self):
        wm = model()
        old = ImpulseWorldModel(1, 65, (16, 16), wm.jmask)
        opt = MuonAdam(old, [old.net], .001, fused=False)
        for p in old.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        data = {"world_model": {**old.state_dict(), "floor": wm.floor}, "learner": {"model": deepcopy(opt.state_dict())}}
        wm.migrate_checkpoint(data)
        wm.migrate_checkpoint(data)
        wm.load_state_dict(data["world_model"], strict=True)
        current = MuonAdam(wm, [wm.net], .001, fused=False)
        current.load_state_dict(data["learner"]["model"])
        for before, after in zip(old.net[-1].parameters(), wm.net[-1].parameters(), strict=True):
            torch.testing.assert_close(before, after[:wm.motion_width])
            self.assertFalse(after[wm.motion_width:].any())
            for key in ("exp_avg", "exp_avg_sq"):
                prior = opt.adam.state[before][key]
                value = current.adam.state[after][key]
                torch.testing.assert_close(value[:wm.motion_width], prior)
                self.assertFalse(value[wm.motion_width:].any())
