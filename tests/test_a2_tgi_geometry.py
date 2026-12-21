# Copyright (c) 2026-2027 zh
"""验证 TGI 的 A2 坐标、接触几何、雅可比和任务状态桥接。"""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from agents.supermimic.interfaces import TaskState
from src.assets.robots.a2.a2_robot import A2_XML
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import THICKNESS
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2Surface
from src.tasks.locomotion.go2_supermimic.mdp.reference_rotations import mat_to_quat, so3_exp
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
    CONTACT_FOUND, FOOT_CONTACT_FORCE, JOINT_TORQUE, LEG_CONTACT_FORCE,
)
from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DYNAMICS, CONTEXT_ENCODER_BIAS, FOOT_NAMES
from src.tasks.locomotion.go2_supermimic.mdp.terrains import PlaneSurface, TerrainSurface
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_geometry import Geometry


class TestGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config_for_robot("a2")
        cls.q = torch.tensor([-.1, .9, -1.8, .1, .9, -1.8] * 2)
        plane = PlaneSurface()
        plane.map = SimpleNamespace(plane=True)
        cls.task = Go2ReferenceTaskModel(cls.cfg, cls.q, torch.tensor([[-3., 3.]] * 12), plane)
        cls.geometry = Geometry(cls.task)

    def test_world_frames_and_contact_jacobian(self):
        model = mujoco.MjModel.from_xml_path(str(A2_XML))
        data = mujoco.MjData(model)
        p = torch.tensor([[.7, -.32, .4]])
        R = so3_exp(torch.tensor([[.2, -.1, 2.8]]))
        q = (self.q + torch.linspace(-.08, .09, 12))[None].requires_grad_()
        S = (p, R, torch.zeros_like(p), torch.zeros_like(p), q, torch.zeros_like(q))
        data.qpos[:] = torch.cat((p, mat_to_quat(R), q.detach()), -1).numpy()[0]
        mujoco.mj_forward(model, data)
        K = self.geometry.context(None, S)
        self.assertEqual(K["tf"].shape, (1, self.geometry.terrain_dim))
        self.assertTrue((K["unsup"] < .05).all())
        geo = K["geo"]
        np.testing.assert_allclose(geo["ax"][0].detach().numpy(), data.xaxis[1:], atol=3.e-7)
        np.testing.assert_allclose(geo["org"][0].detach().numpy(), data.xanchor[1:], atol=3.e-7)
        foot = np.stack([data.site(name).xpos for name in FOOT_NAMES])
        np.testing.assert_allclose(geo["phi"][0, :4].detach().numpy(), foot[:, 2] - .032, atol=2.e-7)
        # 同一作用点的任意三维力，比较每体广义关节力矩与 MuJoCo J^T F。
        bodies = [name + "_calf" for name in FOOT_NAMES]*2 + [name + "_thigh" for name in FOOT_NAMES] + ["base_link"]
        F = torch.tensor([32., -20., 120.])
        lever = geo["x"][0, :, None] - geo["org"][0, None]
        torque = (geo["ax"][0, None] * torch.cross(lever, F.expand_as(lever), dim=-1)).sum(-1) * self.geometry.mask
        for i, body in enumerate(bodies):
            jac = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jac, None, geo["x"][0, i].detach().numpy().astype(float), model.body(body).id)
            np.testing.assert_allclose(torque[i].detach().numpy(), F.numpy() @ jac[:, 6:], atol=2.e-5)
        geo["phi"][0, :4].sum().backward()
        torch.testing.assert_close(q.grad[0], torch.cross(lever[:4].detach(), geo["n"][0, :4, None].expand_as(lever[:4]),
                                                          dim=-1).mul(geo["ax"][0, None].detach()).sum(-1)
                                   .mul(self.geometry.mask[:4]).sum(0))

    def test_hollow_stairs_and_rough_slope(self):
        surface = A2Surface.__new__(A2Surface)
        surface.map = SimpleNamespace(plane=False, size=(10., 3.), cols=4, rows=1,
                                      cfg=SimpleNamespace(course_v4=True))
        surface.slabs = torch.tensor([[[[-5., .95, 0.], [.95, 5., .2]]],
                                      [[[-5., .95, .2], [.95, 5., 0.]]]])
        grid = surface.surface = TerrainSurface()
        grid.origin, grid.res = (-2., -3.), .01
        grid.h = torch.zeros(901, 501)
        grid.h[300:600, 295:] = .2
        grid.h[600:, :295] = .2
        grid.h[:300] = torch.arange(501)[None] * .001
        task = Go2ReferenceTaskModel(self.cfg, self.q, self.task.joint_limits, surface)
        geometry = Geometry(task)
        xyz = torch.tensor([[[1., 1.5, .22], [1., 1.5, .2-THICKNESS-.01], [.94, 1.5, .19],
                             [.96, 4.5, .19], [1., 1.5, .01], [1.2, 1.5, .19]]])
        d, n = geometry._field(xyz)
        torch.testing.assert_close(d, surface.signed_distance(xyz))
        torch.testing.assert_close(n, torch.tensor([[[0., 0., 1.], [0., 0., -1.], [-1., 0., 0.],
                                                    [1., 0., 0.], [0., 0., 1.], [0., 0., 1.]]]))
        slope = torch.tensor([[[0., -1.5, .3]]])
        d, n = geometry._field(slope)
        torch.testing.assert_close(n, torch.tensor([[[-.1, 0., 1.]]])/1.01**.5)
        self.assertAlmostEqual(d.item(), .1/1.01**.5, places=5)
        p = torch.tensor([[.945-.25944, 1.5, .5]], requires_grad=True)
        zero = torch.zeros_like(p)
        S = (p, torch.eye(3)[None], zero, zero, torch.zeros(1, 12), torch.zeros(1, 12))
        K = geometry.context(None, S)
        torch.testing.assert_close(K["unsup"], geometry.unsupported(S))
        self.assertTrue((K["unsup"][:, :2] > .3).all())
        self.assertTrue((K["unsup"][:, 2:] < .05).all())
        K["tf"].sum().backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(p.grad[0, 0].abs().item(), 1.)

    def test_state_roundtrip_forces_and_servo(self):
        state = TaskState(torch.zeros(2, 130), torch.zeros(2, 42), torch.zeros(2, 3), torch.zeros(2, 88))
        state.context[:, CONTEXT_ENCODER_BIAS] = .01
        state.context[:, CONTEXT_DYNAMICS][:, 13:25] = .1
        S = (torch.tensor([[0., 0., .4], [1., 2., .39]]), so3_exp(torch.tensor([[0., 0., 0.], [.2, -.15, 3.1]])),
             torch.ones(2, 3), torch.full((2, 3), .1), self.q.repeat(2, 1), torch.zeros(2, 12))
        F = torch.zeros(2, 13, 3)
        F[:, :4, 2], F[:, 7, 1], F[:, 12, 2] = 100., 10., 90.
        action = torch.full((2, 12), .2, requires_grad=True)
        physical = self.geometry.physical(state, action, S, F, torch.full((2, 13), .7))
        self.assertEqual(physical.shape, (2, 130))
        torch.testing.assert_close(physical[:, FOOT_CONTACT_FORCE], -F[:, :4].flatten(1))
        torch.testing.assert_close(physical[:, LEG_CONTACT_FORCE], torch.full((2, 1), 10.))
        torch.testing.assert_close(physical[:, CONTACT_FOUND], torch.full((2, 4), .7))
        torch.testing.assert_close(physical[:, JOINT_TORQUE], torch.tensor([[4.4, 4.4, 6.6]*4]*2))
        reconstructed = self.geometry.state(TaskState(physical, state.memory, state.command, state.context))
        for x, y in zip(S, reconstructed):
            torch.testing.assert_close(x, y)
        physical[:, JOINT_TORQUE].sum().backward()
        self.assertTrue((action.grad > 0).all())
