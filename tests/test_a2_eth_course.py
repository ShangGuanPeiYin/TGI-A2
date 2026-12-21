# Copyright (c) 2026-2027 zh
"""内容：验证双段上下行板面、承重顺序、平地计时和 ETH 奖励排序。"""

import tempfile
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import TerrainGenerator

from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp import a2_course as course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_curriculum import A2CourseCurriculum
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2CourseMap, A2Surface
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, FOOT_CONTACT_FORCE, FOOT_VELOCITY_XY, POSE


class A2EthCourseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config_for_robot("a2")
        self.cfg.experiment.eth_residual = True
        course.configure_eth_course(self.cfg)
        self.c = A2CourseCurriculum(A2CourseMap(self.cfg.terrain), 2)

    def test_physical_rays_grid_and_model_board_distance(self):
        from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import stair_segments
        terrain = self.c.map
        generator = TerrainGenerator(terrain.generator)
        spec = mujoco.MjSpec()
        generator.compile(spec)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        terrain.bind(torch.as_tensor(generator.terrain_origins))
        with tempfile.TemporaryDirectory() as cache:
            terrain.cfg.field_cache_dir = cache
            surface = A2Surface(model, "cpu", terrain)
        for level in range(6):
            for family in (2, 3):
                origin = generator.terrain_origins[level, family]
                segments = stair_segments(level, (3,3), 1., 9., family==3)
                self.assertAlmostEqual(origin[2], segments[0][2])
                for left, right, top in segments:
                    x, y = origin[0]+(left+right)/2, origin[1]
                    geom = np.array([-1], dtype=np.int32)
                    dist = mujoco.mj_ray(model,data,np.array([x,y,3.]),np.array([0.,0.,-1.]),None,1,-1,geom)
                    self.assertAlmostEqual(3.-dist, top, places=5)
                    xy = torch.tensor([[x,y]],dtype=torch.float32)
                    self.assertAlmostEqual(surface.height_unchecked(xy).item(), top, places=4)
                    if top > 0.:
                        points = torch.tensor([[x,y,top-.0125],[x,y,top-.03]], dtype=torch.float32)
                        sdf = surface.signed_distance(points)
                        self.assertLess(sdf[0].item(),0.)
                        self.assertGreater(sdf[1].item(),0.)

    def test_ascending_descending_require_both_flights(self):
        c = self.c
        c.set_flat_specialist(False)
        c.set_route(torch.tensor([2, 3]), 5)
        segments = c.segments[torch.arange(2), c.levels]
        self.assertEqual(segments.shape, (2, 9, 3))
        torch.testing.assert_close(segments[:, 4, 1] - segments[:, 4, 0], torch.ones(2))
        torch.testing.assert_close(segments[:, 4, 2], torch.tensor([.6,.6]))
        torch.testing.assert_close(segments[:, -1, 2], torch.tensor([1.2,0.]))
        support = torch.ones(2,4, dtype=torch.bool)
        def sample(i):
            left,right,z = segments[:,i,:].unbind(-1)
            x = (left+right)*.5 if i not in (0, 8) else (torch.full_like(z,.6) if i == 0 else left+.5)
            z = z - segments[:,0,2]
            pos = torch.stack([x,x*0,z],-1)
            return pos + torch.tensor([0.,0.,.45]), pos[:,None].expand(-1,4,-1).clone()
        def visit(i):
            return c._complete_route(*sample(i), support)
        self.assertFalse(visit(8).any())
        for i in range(9):
            self.assertEqual(bool(visit(i).all()), i == 8)
        for bad in ("side","underside","skip"):
            c.reset(torch.arange(2), torch.zeros(2,2))
            for i in range(9):
                local,feet = sample(i)
                if i==4:
                    if bad=="side":
                        local[:,1] = 1.4
                    elif bad=="underside":
                        feet[...,2] -= .12
                    else:
                        continue
                self.assertFalse(c._complete_route(local,feet,support).any())

    def test_specialist_success_requires_full_episode_and_no_drift(self):
        c = self.c
        c.reset(torch.arange(2),torch.zeros(2,2))
        pos = torch.tensor([[2.,0.,.5],[2.,.6,.5]])
        class Scene(dict):
            pass
        env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))),
                              episode_length_buf=torch.tensor([200,200]), step_dt=.02)
        command = torch.tensor([[.5,0.,0.],[.5,0.,0.]])
        self.assertFalse(c.finish(env, (), None, command).any())
        pos[:,:2] = torch.tensor([6.,0.])
        env.episode_length_buf[:] = 600
        self.assertEqual(c.finish(env, (), None, command).tolist(), [True, False])

    def test_pairwise_reward_and_support_only_slip(self):
        cfg=self.cfg
        task = SimpleNamespace(cfg=cfg, dt=.02, default_joint_pos=torch.zeros(12),
                               joint_limits=torch.tensor([[-3.,3.]]*12),
                               tracking_velocity=lambda s:s.physical[:,4:7],
                               eth_base=lambda frame:frame[:,:12],
                               surface=SimpleNamespace(progress_goal=lambda origin: origin[:,0]*0 + 2.))
        phys=torch.zeros(4,125)
        before=TaskState(phys,torch.zeros(4,42),torch.tensor([[.5,0.,0.]]*4),torch.zeros(4,88))
        after=before.detached_clone()
        after.physical[:,POSE.start]=.01
        after.physical[1,POSE.start+1]=.5
        after.physical[2,POSE.start]=0.
        after.physical[:,4]=.5
        after.physical[:,CONTACT_FOUND]=1.
        after.physical[:,FOOT_CONTACT_FORCE].reshape(-1,4,3)[:,0,2]=-50
        after.physical[2,FOOT_VELOCITY_XY.start+2]=.6
        after.physical[3,FOOT_VELOCITY_XY.start]=.6
        frame=torch.ones(4,45)*.4
        action=frame[:,:12].clone()
        action[3]+= .4
        t=course.reward_terms(task,before,action,after,torch.zeros(4),frame)
        self.assertEqual(t["command_progress"].tolist(),[1.,1.,0.,1.])
        self.assertEqual(t["cross_track"].tolist(),[0.,1.,0.,0.])
        self.assertEqual(t["foot_slip"].tolist(),[0.,0.,0.,1.])
        torch.testing.assert_close(t["residual_magnitude"], torch.tensor([0.,0.,0.,1.]))
