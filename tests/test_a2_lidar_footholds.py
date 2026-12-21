# Copyright (c) 2026-2027 zh
"""内容：验证 A2 扫描的未知区域、过期处理和跨回合落足标签。

用法：
    python -m unittest discover -s tests -p test_a2_lidar_footholds.py
"""

import unittest

import torch

from src.tasks.locomotion.go2_supermimic.mdp import a2_perception as mapping
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, FEET, FOOT_CONTACT_FORCE, POSE


class A2LidarTests(unittest.TestCase):
    def test_open_stair_edge_keeps_both_measured_tread_heights(self):
        position = torch.tensor([[0., 0., .5]])
        yaw = time = torch.zeros(1)
        hits = torch.tensor([[[0., 0., 0.], [.075, 0., .20]]])
        memory = mapping.pointcloud_map(hits, torch.ones(1, 2, dtype=torch.bool), position, yaw, time)
        centers = torch.tensor([[.030, 0., .045, 0., .15, 0., 1., 0.]])
        frame = mapping.foothold_scan(memory, centers, torch.zeros(1, 1, 25, 2), position, yaw, time)
        torch.testing.assert_close(frame[:, 8:108:25], torch.tensor([[-.50, -.30, 0., 0.]]))
        torch.testing.assert_close(frame[:, 108:208:25], torch.tensor([[1., 1., 0., 0.]]))

    def test_patch_uses_25_distinct_measurements_in_capture_axes(self):
        grid = torch.arange(mapping.GRID_CELLS).reshape(mapping.NX, mapping.NY).float() / 1000
        source = torch.cat((grid.flatten(), torch.zeros(5)))[None]
        # 采集后机身转过 90 度，中心变换到旧图上 x=0.15，网格偏移保持旧图的方向。
        centers = torch.tensor([[0., -.15]]).repeat(1,4)
        axis = torch.arange(-2, 3)
        offsets = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(1,1,25,2)
        out = mapping.foothold_scan(source, centers, offsets, torch.zeros(1,3),
                                    torch.tensor([torch.pi/2]), torch.zeros(1))
        ix = round((.15 - mapping.X_MIN) / mapping.RESOLUTION)
        iy = round(-mapping.Y_MIN / mapping.RESOLUTION)
        expected = grid[ix-2:ix+3, iy-2:iy+3].flatten()
        torch.testing.assert_close(out[0, 8:108].reshape(4,25), expected.expand(4,25))
        self.assertTrue(out[0, 108:208].bool().all())

    def test_touchdown_uses_first_bearing_contact(self):
        predictor = mapping.FootholdPredictor(torch.zeros(1, 4, 2))
        initial = torch.zeros(1, 130)
        # 前三脚从摆动开始。第四脚起点已承重，持续触地卸载再承重不应产生下一落点。
        initial[:, CONTACT_FOUND][:, 3] = 1.
        initial[:, FOOT_CONTACT_FORCE].reshape(1, 4, 3)[:, 3, 2] = -80.
        targets = torch.zeros(1, 3, 130)
        targets[..., CONTACT_FOUND] = 1.
        forces = targets[..., FOOT_CONTACT_FORCE].unflatten(-1, (4, 3))
        forces[:, 0] = torch.tensor([[30., 0., -42.], [0., 0., 50.], [0., 0., -1.], [0., 0., -1.]])
        forces[:, 1:, :, 2] = -80.
        targets[:, 0, FEET] = .40
        targets[:, 1, FEET] = .05
        targets[:, 2, FEET] = .20
        _, count, error = mapping.touchdown_supervision(predictor, torch.zeros(1, 45), initial, targets,
                                                        torch.ones(1, 3, dtype=torch.bool),
                                                        torch.tensor([[False, False, False, True]]))
        self.assertEqual(count.item(), 3)
        self.assertAlmostEqual(error.item(), .05 * 2**.5, places=6)

    def test_official_targets_latch_across_low_load_window_and_reset(self):
        # t=1 是同一支撑相中的短暂卸载，t=3 真正离地，t=4 在另一位置承重。
        states = torch.zeros(1, 7, 130)
        states[..., CONTACT_FOUND] = 1.
        states[:, 3, CONTACT_FOUND] = 0.
        forces = states[..., FOOT_CONTACT_FORCE].unflatten(-1, (4, 3))
        forces[..., 2] = -80.
        forces[:, 1, :, 2] = -3.
        states[:, :, FEET] = .08
        states[:, 4, FEET] = .21
        held = torch.zeros(1, 4, dtype=torch.bool)
        latches = []
        for frame in states.unbind(1):
            held = mapping.support_latch(frame, held)
            latches.append(held)
        latches = torch.stack(latches, 1)
        done = torch.zeros(1, 7, dtype=torch.bool)
        done[:, 5] = True
        full, full_valid = mapping.foothold_training_labels(states, done, latches)
        cut, cut_valid = mapping.foothold_training_labels(states[:, 1:], done[:, 1:], latches[:, 1:])
        torch.testing.assert_close(full[:, 1:], cut)
        torch.testing.assert_close(full_valid[:, 1:], cut_valid)
        self.assertTrue(full_valid[:, :4].all())
        self.assertFalse(full_valid[:, 4:].any())
        torch.testing.assert_close(cut[:, 0], torch.full((1, 4, 2), .21))
        done[:, 2] = True
        _, cut_valid = mapping.foothold_training_labels(states[:, 1:], done[:, 1:], latches[:, 1:])
        self.assertFalse(cut_valid[:, 0].any())

    def test_official_targets_follow_yaw_and_strict_window_tail(self):
        # 根节点起向 90 度，落足帧已转向 0 度；四足序号用不同 x 区分。
        states = torch.zeros(1, 3, 130)
        states[:, 0, POSE] = torch.tensor([1., 2., torch.pi/2])
        states[:, 2, POSE] = torch.tensor([1., 3., 0.])
        foot = states[:, 2, FEET].unflatten(-1, (4, 3))
        foot[..., 0] = torch.tensor([.1, .2, .3, .4])
        held = torch.zeros(1, 3, 4, dtype=torch.bool)
        held[:, 2] = True
        xy, valid = mapping.foothold_training_labels(states, torch.zeros(1, 3, dtype=torch.bool), held)
        torch.testing.assert_close(xy[0,0], torch.tensor([[1.,-.1],[1.,-.2],[1.,-.3],[1.,-.4]]))
        self.assertTrue(valid[:, :2].all())
        self.assertFalse(valid[:, -1].any())
        _, limited = mapping.foothold_training_labels(states, torch.zeros(1, 3, dtype=torch.bool), held,
                                                     max_steps=1)
        self.assertFalse(limited[:, 0].any())
        self.assertTrue(limited[:, 1].all())

    def test_map_uses_only_visible_returns_and_expires(self):
        position = torch.tensor([[1., 2., .5]])
        yaw = torch.tensor([.6])
        centers = torch.tensor([[0., 0., .225, .15, -.225, -.15, .45, -.375]])
        world_xy = mapping.yaw_transform(centers.view(1, 4, 2), yaw[:, None]) + position[:, None, :2]
        hits = torch.cat((world_xy, torch.tensor([[[.10], [.20], [.15], [.05]]])), -1)
        time = torch.zeros(1)
        memory = mapping.pointcloud_map(hits, torch.tensor([[True, True, False, True]]), position, yaw, time)
        offsets = torch.zeros(1, 1, 25, 2)
        result = mapping.foothold_scan(memory, centers, offsets, position, yaw, time)
        torch.testing.assert_close(result[:, 8:108:25], torch.tensor([[-.40, -.30, 0., -.45]]))
        torch.testing.assert_close(result[:, 108:208:25], torch.tensor([[1., 1., 0., 1.]]))
        stale = mapping.foothold_scan(memory, centers, offsets, position, yaw, time + .41)
        self.assertEqual(stale[:, 8:208].count_nonzero(), 0)
        self.assertEqual(stale[:, -1].item(), 1.)

    def test_touchdown_labels_do_not_cross_resets(self):
        predictor = mapping.FootholdPredictor(torch.zeros(1, 4, 2))
        observation = torch.zeros(2, 45)
        initial = torch.zeros(2, 130)
        targets = torch.zeros(2, 32, 130)
        targets[:, 19:, CONTACT_FOUND] = 1.
        targets[:, 19:, FOOT_CONTACT_FORCE.start+2:FOOT_CONTACT_FORCE.stop:3] = -80.
        targets[:, :, FEET] = .05
        valid = torch.ones(2, 32, dtype=torch.bool)
        valid[:, 14:] = False
        loss, count, error_m = mapping.touchdown_supervision(predictor, observation, initial, targets, valid,
                                                               torch.zeros(2, 4, dtype=torch.bool))
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(count.item(), 0)
        loss, count, error_m = mapping.touchdown_supervision(predictor, observation, initial, targets,
                                                            torch.ones_like(valid), torch.zeros(2, 4, dtype=torch.bool))
        self.assertEqual(count.item(), 8)
        self.assertAlmostEqual(error_m.item(), .05 * 2**.5, places=6)
        predictor.ready.fill_(True)
        torch.nn.init.zeros_(predictor.normalized.model.net[-1].bias)
        loss, _, _ = mapping.touchdown_supervision(predictor, observation, initial, targets,
                                                  torch.ones_like(valid), torch.zeros(2, 4, dtype=torch.bool))
        loss.backward()
        self.assertGreater(predictor.normalized.model.net[-1].bias.grad.abs().sum().item(), 0.)
        torch.testing.assert_close(torch.jit.script(predictor)(observation), predictor(observation))

    def test_v5_missing_first_scan_recovery_expiry_and_reset(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
        from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
        from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DIM, ELAPSED_TIME

        cfg = config_for_robot("a2")
        cfg.terrain.course_v5 = cfg.terrain.v5_full = True
        task = Go2ReferenceTaskModel(cfg, torch.zeros(12), torch.tensor([[-3., 3.]] * 12), None)
        task.terrain_geom = torch.tensor([True])
        hits = torch.tensor([[[0., 0., .1], [.075, 0., .3]]])
        data = SimpleNamespace(distances=torch.zeros(1, 2), normals_w=torch.ones_like(hits), hit_pos_w=hits)
        sensor = SimpleNamespace(data=data, _ray_geomid=torch.zeros(1, 2, dtype=torch.long))
        env = SimpleNamespace(scene={"a2_lidar": sensor})
        physical, context = torch.zeros(1, 130), torch.zeros(1, CONTEXT_DIM)
        state = task.initialize_state(physical, context)

        def sample(tick, valid):
            state.memory[:, ELAPSED_TIME] = tick * task.dt
            data.distances.fill_(float(valid))
            task.capture_lidar(env, state, slice(None))
            return state.memory[:, task.map_memory]

        with patch("warp.to_torch", lambda x: x):
            self.assertEqual(sample(0, False)[0, -1], -1.)
            self.assertEqual(sample(1, True)[0, -1], -1.)
            good = sample(5, True).clone()
            self.assertAlmostEqual(good[0, -1].item(), .10)
            torch.testing.assert_close(sample(10, False), good)
            stale = sample(30, False)
            result = mapping.foothold_scan(stale, torch.zeros(1, 8), task.patch_offsets,
                                           torch.zeros(1, 3), torch.zeros(1), torch.tensor([.6]))
            self.assertEqual(result[:, 108:208].count_nonzero(), 0)
            state = task.initialize_state(physical, context)
            reset = sample(0, False)
            self.assertEqual(reset[0, -1], -1.)
            self.assertTrue((reset[:, :mapping.GRID_CELLS] == mapping.UNKNOWN).all())
