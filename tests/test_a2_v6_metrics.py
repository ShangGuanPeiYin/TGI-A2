# Copyright (c) 2026-2027 zh
"""内容：核对 V6 的路线、单足频率、上楼姿态及首回合终态统计。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import V6_LAYOUTS, V6_RISES
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
    CONTACT_FOUND, FEET, FOOT_CONTACT_FORCE, KNEES, LEG_CONTACT_FORCE, PHYSICAL_DIM, POSE, VELOCITY_HEADING,
)
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN
from src.tasks.locomotion.go2_supermimic.rl import a2_v6_evaluation as evaluation


def make_env(mode, rows, targets=None, *, trot=False):
    routes = evaluation.cases(mode, targets, trot=trot)
    speed = torch.tensor([vx for _, _, vx in routes]).repeat_interleave(32 if mode == "gate" else 64)
    n = len(speed)
    env = Mock()
    env.reset.return_value = {"observation": torch.ones(n, 51)}
    a = env.adapter
    c = a.terrain_curriculum
    c.v6, c.heights, c.map.rows = True, V6_RISES[:rows], rows
    c.schedule.trot = trot
    c.rises = torch.tensor(c.heights)
    c.reverse = torch.zeros(n, dtype=torch.bool)
    c.last_stalled = torch.zeros_like(c.reverse)
    c.failure_reasons = torch.zeros(3, n, dtype=torch.bool)
    c.route_segment = torch.zeros(n, dtype=torch.long)
    c.segments = torch.zeros(2, rows, 42, 3)
    c.segments[:, :, 1, 0], c.segments[:, :, -1, 0] = 1., 2.
    a.step_dt = .25
    a.task.yaw.return_value = torch.where(speed < 0., torch.pi, torch.pi/6)
    a.task.world_position.return_value = torch.zeros(n, 3)
    a.task.support_latch.return_value = torch.zeros(n, 4, dtype=torch.bool)
    a.get_state.return_value = SimpleNamespace(command=speed[:, None])
    return env


class V6MetricsTests(unittest.TestCase):
    def test_trot_requires_alternation_on_both_routes(self):
        env = make_env("gate", 20, [4, 4], trot=True)
        a = env.adapter
        c = a.terrain_curriculum
        n = len(c.reverse)
        idx = torch.arange(n) % 32
        p = torch.zeros(n, PHYSICAL_DIM)
        p[:, POSE.start] = 1.4
        p[:, KNEES].view(n, 4, 3)[:, :, 2] = .15
        state = SimpleNamespace(physical=p, context=torch.zeros(n, CONTEXT_ORIGIN.stop))
        a.task.world_position.return_value[:, 0] = 1.4
        a.task.support_latch.side_effect = lambda s: p[:, CONTACT_FOUND].bool()

        def step(action):
            # 相同逐级通过数。0 号不换腿，1 号单足支撑，2 号非足碰撞，3 号仅换一次。
            t = env.step.call_count
            contact = p[:, CONTACT_FOUND]
            contact[:] = torch.tensor([1., 0., 0., 1.]) if t % 2 else torch.tensor([0., 1., 1., 0.])
            contact[idx == 0] = 1.
            contact[idx == 1] = torch.tensor([1., 0., 0., 0.])
            contact[idx == 3] = torch.tensor([1., 0., 0., 1.]) if t <= 4 else torch.tensor([0., 1., 1., 0.])
            p[:, FOOT_CONTACT_FORCE].view(n, 4, 3)[:, :, 2] = -50. * contact
            p[idx == 2, LEG_CONTACT_FORCE] = 5.
            done = torch.full((n,), t == 8)
            c.last_strict_success = a.last_course_success = done
            return env.reset.return_value, None, torch.zeros_like(done), done, {"final_state": state}

        env.step.side_effect = step
        with TemporaryDirectory() as tmp, patch.object(evaluation, "make_playback", return_value=(env, Mock())):
            output = Path(tmp) / "result.json"
            evaluation.evaluate("model.pt", "gate", [4, 4], 42, "cpu", output)
            for group in json.loads(output.read_text())["results"]:
                self.assertEqual(group["controlled"], 32)
                self.assertEqual(group["trot_pass"], 28)

    def test_routes(self):
        self.assertEqual(evaluation.cases("gate", [9, 7])[2:], [(3, 7, -.2), (3, 7, -.3)])
        ((family, row, speed),) = evaluation.cases("down40", None)
        self.assertEqual((family, V6_LAYOUTS[row], V6_RISES[row], speed), (3, (40,), .20, -.3))

    def test_first_episode(self):
        env = make_env("down40", 18)
        a = env.adapter
        c = a.terrain_curriculum
        a.task.support_latch.side_effect = lambda state: state.latch
        a.get_state.return_value.latch = torch.tensor([[True, False, False, False]] * 64)
        first = torch.arange(64) < 32

        def step(action):
            # 前半组第一拍即失败。第二拍加入重置后的极端下降速度和新足印，均不得计入。
            next_frame = env.step.call_count == 2
            state = SimpleNamespace(physical=torch.zeros(64, PHYSICAL_DIM), latch=torch.ones(64, 4, dtype=torch.bool))
            state.latch[:, 2:] = next_frame
            state.latch[~first, 3] = False
            state.physical[:, VELOCITY_HEADING.stop-1] = -1.
            state.physical[first, VELOCITY_HEADING.stop-1] = -9. if next_frame else -1.5
            c.failure_reasons.zero_()
            c.failure_reasons[0, :8] = True
            c.failure_reasons[1, 8:16] = True
            c.failure_reasons[2, 16:32] = True
            c.last_strict_success = a.last_course_success = ~first & next_frame
            return {"observation": torch.ones(64, 51)}, None, first, a.last_course_success, {"final_state": state}

        env.step.side_effect = step
        with TemporaryDirectory() as tmp, patch.object(evaluation, "make_playback", return_value=(env, Mock())) as make:
            output = Path(tmp) / "down40.json"
            evaluation.evaluate("model.pt", "down40", None, 12017, "cpu", output)
            self.assertEqual(make.call_args.kwargs["evaluation_seed"], 12017)
            self.assertEqual(make.call_args.kwargs["num_envs"], 64)
            result, = json.loads(output.read_text())["results"]
        self.assertEqual(result["rear_coverage"], 1.)
        self.assertNotIn("front_posture_passed", result)
        self.assertEqual(len(result["first_unconfirmed_segment"]), 32)
        self.assertEqual(result["controlled"], 32)
        self.assertEqual(result["fall"], 32)
        self.assertEqual([result[k + "_failures"] for k in ("tilt", "clearance", "lane")], [8, 8, 16])
        self.assertEqual(result["peak_drop_over_1mps_rate"], .5)
        self.assertEqual(result["mean_peak_descent_mps"], 1.25)
        self.assertEqual(result["min_hz"], 0.)
        self.assertAlmostEqual(result["max_hz"], 8/3, places=6)
        torch.testing.assert_close(torch.tensor(result["foot_frequency_hz"]), torch.tensor([0., 8/3, 4/3, 0.]))

    def test_front_posture_on_stairs(self):
        env = make_env("final", 20)
        a = env.adapter
        c = a.terrain_curriculum
        n = len(c.reverse)
        state = SimpleNamespace(physical=torch.zeros(n, PHYSICAL_DIM), context=torch.zeros(n, CONTEXT_ORIGIN.stop))
        state.context[:, CONTEXT_ORIGIN.start] = 4.
        p = state.physical
        p[:, POSE] = torch.tensor([4.5, 0., torch.pi/6])
        p[:, CONTACT_FOUND] = 1.
        load = p[:, FOOT_CONTACT_FORCE].view(n, 4, 3)
        load[:, :, 2] = -10.
        # 每组仅头五个样本位于首级边缘，另设顶台、前平地、无承重和仅右足进阶。
        idx = torch.arange(n) % 64
        feet = p[:, FEET].view(n, 4, 3)
        feet[idx < 5, :2, 1] = -1.
        feet[idx == 5, :2, 1] = -3.
        feet[idx == 6, :2, 1] = -2.
        load[idx == 6, :2, 2] = 0.
        feet[idx == 7, 1, 1] = -2.
        dz = p[:, KNEES].view(n, 4, 3)[:, :2, 2]
        dz[:] = .15
        dz[0, 0] = -.05
        dz[64:66, 0] = .04
        dz[4*64:5*64, 1] = .09
        load[9*64:10*64, 1, 2] = 0.

        def step(action):
            # 首拍完成的轨迹在第二拍仍有承重，但不能重复累计。
            done = (idx < 8) | (env.step.call_count == 2)
            c.last_strict_success = a.last_course_success = done
            return env.reset.return_value, None, torch.zeros_like(done), done, {"final_state": state}

        env.step.side_effect = step
        with TemporaryDirectory() as tmp, patch.object(evaluation, "make_playback", return_value=(env, Mock())):
            output = Path(tmp) / "final.json"
            evaluation.evaluate("model.pt", "final", None, 42, "cpu", output)
            summary = json.loads(output.read_text())
        groups = summary["results"]
        self.assertTrue(all(g["controlled"] == 64 for g in groups))
        self.assertEqual(groups[0]["front_support_samples"], [5, 6])
        self.assertAlmostEqual(groups[0]["front_shank_mean_dz_m"][0], .11)
        self.assertAlmostEqual(groups[0]["front_shank_flat_rate"][0], .20)
        self.assertTrue(groups[0]["front_posture_passed"])
        self.assertFalse(groups[1]["front_posture_passed"])
        self.assertFalse(groups[4]["front_posture_passed"])
        self.assertFalse(groups[9]["front_posture_passed"])
        self.assertNotIn("front_posture_passed", groups[8])
        self.assertFalse(summary["stairs_passed"] or summary["rough_and_40_passed"] or summary["passed"])

    def test_leg_contact_first_episode_and_final_gate(self):
        for mode, per_group in (("gate", 32), ("final", 64)):
            env = make_env(mode, 20, [9, 7])
            a = env.adapter
            c = a.terrain_curriculum
            n = len(c.reverse)
            idx = torch.arange(n) % per_group
            p = torch.zeros(n, PHYSICAL_DIM)
            p[:, POSE.start] = 1.5
            p[:, CONTACT_FOUND] = 1.
            p[:, FOOT_CONTACT_FORCE].view(n, 4, 3)[:, :, 2] = -10.
            p[:, KNEES].view(n, 4, 3)[:, :, 2] = .15
            state = SimpleNamespace(physical=p, context=torch.zeros(n, CONTEXT_ORIGIN.stop))

            def step(action):
                second = env.step.call_count == 2
                done = (idx < 2) | second
                # 0 号终态碰腿，1 号重置后才碰腿，2~5 号持续碰腿，6 号只在第二拍碰腿。
                p[:, LEG_CONTACT_FORCE] = .99
                p[(idx >= 2) & (idx < 6), LEG_CONTACT_FORCE] = 2.
                p[idx == int(second), LEG_CONTACT_FORCE] = 1.
                if second:
                    p[idx == 6, LEG_CONTACT_FORCE] = 1.
                    if mode == "final":
                        p[9*64 + 7, LEG_CONTACT_FORCE] = 1.
                elif mode == "gate":
                    p[0, VELOCITY_HEADING.stop - 1] = -1.1
                c.last_strict_success = a.last_course_success = done
                return env.reset.return_value, None, torch.zeros_like(done), done, {"final_state": state}

            env.step.side_effect = step
            with TemporaryDirectory() as tmp, patch.object(evaluation, "make_playback", return_value=(env, Mock())):
                output = Path(tmp) / "result.json"
                evaluation.evaluate("model.pt", mode, [9, 7], 42, "cpu", output)
                summary = json.loads(output.read_text())
            groups = summary["results"]
            self.assertEqual(groups[0]["leg_contact_episodes"], 6)
            self.assertEqual(groups[0]["clean_controlled"], per_group - 6)
            self.assertNotIn("clean_controlled", groups[2])
            if mode == "gate":
                self.assertEqual(summary["counts"], [[31, 32], [32, 32]])
            else:
                self.assertTrue(summary["stairs_passed"])
                self.assertEqual(groups[9]["controlled"], 64)
                self.assertEqual(groups[9]["clean_controlled"], 57)
                self.assertFalse(summary["rough_and_40_passed"] or summary["passed"])
