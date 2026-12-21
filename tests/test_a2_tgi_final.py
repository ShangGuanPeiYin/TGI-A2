# Copyright (c) 2026-2027 zh
"""TGI 终验必须覆盖全档位、两种传感器故障对照和真实训练时限。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import V6_RISES
from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import trot_speeds
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import PHYSICAL_DIM
from src.tasks.locomotion.go2_supermimic.rl import a2_v6_evaluation as ev
from test_a2_v6_metrics import make_env


class TGIFinalTests(unittest.TestCase):
    def test_routes_conditions_and_regression(self):
        env = make_env("final", 25, trot=True)

        def rollout(env, policy, routes, width, n, seed, device, condition):
            self.assertEqual(width * n, 704)
            self.assertEqual(env.adapter.task.cfg.noise.add_noise, condition == "noisy")
            self.assertEqual(env.adapter.task.missed_scan_s, ev.MISSED_SCAN_S if condition == "lost_scan" else None)
            return [dict(family=f, row=row, speed=vx, seed=seed, controlled=64, fall=0, clean_controlled=64,
                         front_posture_passed=True, condition=condition, missed_scan_episodes=64,
                         trot_pass=57 if condition == "noisy" and row == 0 else 64) for f, row, vx in routes]

        with TemporaryDirectory() as tmp, patch.object(ev, "make_playback", return_value=(env, Mock())), \
                patch.object(ev, "_rollout", side_effect=rollout):
            output = Path(tmp) / "final.json"
            ev.evaluate("model.pt", "final", None, 30017, "cpu", output)
            summary = json.loads(output.read_text())
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["condition_passed"], dict(clean=True, noisy=False, lost_scan=True))
        clean = summary["results"]
        nominal = [(r["family"], r["row"], r["speed"]) for r in clean]
        expected = ev.cases("reference", None, trot=True)
        expected[8] = (1, 24, .5)
        self.assertEqual(nominal[:11], expected)
        self.assertEqual(len(nominal), len(set(nominal)))
        for i, rise in enumerate(V6_RISES):
            if rise <= .20:
                for family in (2, 3):
                    for speed in trot_speeds(rise, family == 3):
                        self.assertIn((family, i, speed), nominal)
        for batch in summary["robustness"].values():
            self.assertEqual([(r["family"], r["row"], r["speed"]) for r in batch], nominal)
            self.assertEqual([r["seed"] for r in batch], [r["seed"] for r in clean])
        clean[12]["trot_pass"] = 57
        self.assertFalse(ev._verdict({"clean": clean}, True)["passed"])
        clean[12]["trot_pass"] = 64
        missed = summary["robustness"]["lost_scan"]
        missed[0]["missed_scan_episodes"] = 0
        self.assertFalse(ev._verdict({"clean": clean, "lost_scan": missed}, True)["passed"])

    def test_group_posture_cannot_mask_bad_episodes(self):
        samples = torch.ones(64, 2)
        flat = torch.zeros_like(samples)
        flat[:7] = 1.
        dz = torch.where(flat.bool(), .04, .12)
        self.assertTrue(ev.front_posture_pass(samples.sum(0), flat.mean(0), dz.mean(0)))
        self.assertEqual(int(ev.episode_posture(samples, flat, dz).sum()), 57)

    def test_single_scan_is_dropped_and_next_scan_recovers(self):
        from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
        from src.tasks.locomotion.go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
        from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DIM, ELAPSED_TIME

        cfg = config_for_robot("a2")
        cfg.terrain.course_v5 = cfg.terrain.v5_full = True
        task = Go2ReferenceTaskModel(cfg, torch.zeros(12), torch.tensor([[-3., 3.]] * 12), None)
        task.missed_scan_s = ev.MISSED_SCAN_S
        task.terrain_geom = torch.tensor([True])
        hits = torch.tensor([[[0., 0., .1], [.075, 0., .3]]])
        data = SimpleNamespace(distances=torch.ones(1, 2), normals_w=torch.ones_like(hits), hit_pos_w=hits)
        sensor = SimpleNamespace(data=data, _ray_geomid=torch.zeros(1, 2, dtype=torch.long))
        env = SimpleNamespace(scene={"a2_lidar": sensor})
        state = task.initialize_state(torch.zeros(1, 130), torch.zeros(1, CONTEXT_DIM))
        with patch("warp.to_torch", lambda x: x):
            for time, expected in ((1.3, 1.3), (1.4, 1.3), (1.5, 1.5)):
                state.memory[:, ELAPSED_TIME] = time
                task.capture_lidar(env, state, slice(None))
                self.assertAlmostEqual(state.memory[0, task.map_memory.stop - 1].item(), expected)

    def test_long_descent_timeout(self):
        env = make_env("down40", 25)
        a = env.adapter
        c = a.terrain_curriculum
        a.step_dt, a.cfg.env.episode_length_s = 1., 72.
        c.segments[:, :, -1, 0] = 8.95
        a.get_state.return_value.command.fill_(-.18)
        state = SimpleNamespace(physical=torch.zeros(64, PHYSICAL_DIM))

        def step(action):
            done = torch.full((64,), env.step.call_count == 73)
            c.last_strict_success = a.last_course_success = done
            return env.reset.return_value, None, torch.zeros_like(done), done, {"final_state": state}

        env.step.side_effect = step
        result, = ev._rollout(env, Mock(), [(3, 13, -.18)], 1, 64, 42, "cpu", "clean")
        self.assertEqual(env.step.call_count, 72)
        self.assertEqual(result["success"], 0)
