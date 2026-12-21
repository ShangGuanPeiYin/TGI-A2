# Copyright (c) 2026-2027 zh
"""内容：验证 V4 迁移、变长路线命名、步态晋级和真实／想象奖励。
用法：
    PYTHONPATH=. python tests/test_a2_v4_migration.py <model_85000.pt>
    PYTHONPATH=. python tests/test_a2_v4_migration.py <model_85000.pt> --trained <model_110000.pt>
"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import torch

from agents.supermimic.interfaces import append_history
from scripts.evaluate_a2 import evaluation_cases
from src.tasks.locomotion.go2_supermimic.config.robots import (
    config_for_robot, configure_a2_v2, configure_a2_v3, configure_a2_v4,
)
from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import configure_eth_course
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_curriculum import A2CourseCurriculum
from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import A2CourseMap
from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import (
    absolute_joint_power, v4_gait_passes, v5_gait_passes,
)
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import JOINT_TORQUE, JOINT_VELOCITY
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner
from src.tasks.locomotion.go2_supermimic.rl.training import _resolve_task_config


class V4StageTests(unittest.TestCase):
    def test_layouts_and_stage_order(self):
        cfg = config_for_robot("a2")
        cfg.experiment.route_tracking = cfg.experiment.eth_residual = True
        configure_eth_course(cfg)
        configure_a2_v2(cfg, 30000)
        with self.assertRaises(ValueError):
            configure_a2_v4(cfg, 85000)
        configure_a2_v3(cfg, 60000)
        configure_a2_v4(cfg, 85000)
        with self.assertRaises(ValueError):
            configure_a2_v4(cfg, 85000)
        self.assertEqual(cfg.runner.max_iterations, 110000)
        self.assertGreaterEqual(cfg.env.episode_length_s, 9.5 / .3)
        cases = evaluation_cases(A2CourseCurriculum(A2CourseMap(cfg.terrain), 64))
        names = {name for name, _, _ in cases}
        self.assertEqual(len(names), len(cases))
        for direction in ("up", "down"):
            for layout in ("3+3", "4+2", "2+4", "8", "40"):
                self.assertIn(f"open_stairs_{direction}_0.20m_{layout}", names)

    def test_gait_gate_requires_speed_and_valid_gait(self):
        walk = dict(frequency_hz=[2.5]*4, stride_length_m=[.2]*4, slip_mps=.04,
                    support_samples=[20]*4, strides=[5]*4)
        report = dict(stair_gate_pass=True, actor={"cases": {"0.5": walk}})
        self.assertTrue(v4_gait_passes(report))
        for key, bad in (("frequency_hz", [6.]*4), ("stride_length_m", [.08]*4),
                         ("strides", [0]*4), ("support_samples", [0]*4), ("slip_mps", .14)):
            old, walk[key] = walk[key], bad
            self.assertFalse(v4_gait_passes(report))
            walk[key] = old
        report["stair_gate_pass"] = False
        self.assertFalse(v4_gait_passes(report))

    def test_v5_power_and_flat_gate(self):
        physical = torch.zeros(1, 130)
        physical[:, JOINT_TORQUE] = torch.tensor([2., -2.] * 6)
        physical[:, JOINT_VELOCITY] = 3.
        self.assertEqual(absolute_joint_power(physical).item(), 72.)
        walk = dict(frequency_hz=[2.8]*4, stride_length_m=[.17]*4, slip_mps=.05, fell=0,
                    absolute_power_w=95., support_samples=[20]*4, strides=[5]*4)
        cases = {"0.3": {"fell": 0}, "0.5": walk, "0.6": {"fell": 0}}
        report = dict(stair_gate_pass=True, actor={"cases": cases})
        self.assertTrue(v5_gait_passes(report))
        for key, value in (("frequency_hz", [2.81]*4), ("absolute_power_w", 96.), ("stride_length_m", [.16]*4)):
            cases["0.5"] = {**walk, key: value}
            self.assertFalse(v5_gait_passes(report))
        cases["0.5"] = walk
        cases["0.3"]["fell"] = 1
        self.assertFalse(v5_gait_passes(report))


def preflight(path, directory, num_envs):
    start = torch.load(path, map_location="cpu", weights_only=False)["iteration"]
    args = SuperMimicTrainConfig(resume=path, num_envs=num_envs, continue_run=True, reset_critic=True,
                                a2_v4_start=start)
    cfg, resume, _ = _resolve_task_config("Unitree-A2-SuperMimic-Course", args)
    runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=directory, initialize_eth=False)
    try:
        old = runner.load(resume, continue_run=True, reset_critic=True)
        env, task, learner = runner.env, runner.task, runner.learner
        assert learner.actor_frozen_until == start + 500
        for optimizer in (learner.actor_optimizer, learner.model_optimizer, learner.critic_optimizer):
            assert not optimizer.state
        for module, key in ((runner.model, "world_model"), (runner.actor, "actor")):
            assert all(torch.equal(tensor, old[key][k]) for k, tensor in module.state_dict().items())
        assert any(not torch.equal(v, old["critic"][k]) for k, v in runner.critic.state_dict().items())
        for i in (start, start + 500, start + 501, start + 700, cfg.runner.max_iterations):
            learner.schedule(i)
            assert (learner.actor_optimizer.param_groups[0]["lr"] > 0) == (i > start + 500)
        learner.schedule(start)
        runner.reset_collection()
        state, history = runner.current, runner.history
        previous = checkpoint_actor(old)[0].to(runner.device)
        with torch.no_grad():
            assert torch.equal(previous(history), runner.actor(history))
        # 真实网络和真实世界模型执行八步并反传，不在预检时更新权重。
        imagined, frames, ground = state, history, task.prepare_imagination(state)
        objective = 0.
        for _ in range(cfg.algo.horizon):
            imagined, frames, reward, failure, _, ground = learner.imagination._step(imagined, frames, ground)
            assert torch.isfinite(reward + failure).all()
            objective = objective + reward.mean()
        objective.backward()
        grads = [p.grad for p in runner.actor.policy_parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max() > 0 for g in grads)
        with torch.no_grad():
            course = env.terrain_curriculum
            print("Families", course.groups.bincount().tolist(), "levels", course.levels.bincount().tolist())
            assert course.levels.max() == course.max_level
            peak = {k: torch.zeros((), device=runner.device) for k in (
                "short_swing", "smoothness", "front_edge_clearance", "under_tread", "descent_overspeed")}
            for _ in range(200):
                action = runner.actor(history)
                result = env.step(action, decision_frame=history[:, -1])
                terms = task.reward_terms(state, action, result.final_state, result.terminated.float(), history[:, -1])
                assert set(terms) == set(env._reward_names)
                expected = task.dt * sum(getattr(cfg.reward.scales, k)*v for k, v in terms.items())
                torch.testing.assert_close(result.reward, expected)
                assert torch.isfinite(result.final_state.data).all()
                for k in peak:
                    peak[k] = torch.maximum(peak[k], terms[k].abs().max())
                state = result.next_state
                obs = task.observe(state, noisy=True)
                history = torch.where((result.truncated | result.terminated)[:, None, None],
                                      obs[:, None], append_history(history, obs))
            print("Peak absolute terms", {k: float(v) for k, v in peak.items()})
            assert min(peak.values()) > .01
            course.flat_eval_streak = 2
            dest = directory / f"model_{start}.pt"
            runner.save(dest)
            source = load_playback_source(dest)
            assert source.cfg.terrain.course_v4 and source.cfg.reward.scales.short_swing < 0
            actor = checkpoint_actor(source.checkpoint)[0].to(runner.device)
            assert not actor.cadence_control
            assert torch.equal(actor(history), runner.actor(history))
            course.flat_eval_streak = 0
            runner.load(dest, continue_run=True)
            assert runner.learner.actor_frozen_until == start + 500 and course.flat_eval_streak == 2
            assert torch.equal(actor(history), runner.actor(history))
        print("Peak GPU reserved MiB", torch.cuda.max_memory_reserved() // 2**20)
        print("PASS: A2 migration, gradients, physical replay, checkpoint and playback")
    finally:
        runner.close()
        runner.env.close()


def verify_training(path, trained):
    source = torch.load(path, map_location="cpu", weights_only=False)
    playback = load_playback_source(trained)
    final = playback.checkpoint
    report = json.loads((trained.parent / "timing_summary.json").read_text())["run"]
    assert report["success"] and report["runner_internal_seconds"] >= 600
    assert report["start_iteration"] == source["iteration"] == 85000
    assert report["final_iteration"] == final["iteration"] == report["target_iteration"] == 110000
    assert report["new_training_real_steps"] == (110000-85000)*report["num_envs"]*8
    assert final["a2_v4"] and playback.cfg.terrain.course_v4
    assert "a2_v5" not in final and not playback.cfg.terrain.course_v5
    for name in ("actor", "world_model", "critic"):
        assert all(torch.isfinite(t).all() for t in final[name].values())
        assert any(not torch.equal(t, source[name][k]) for k, t in final[name].items())
    assert all(torch.equal(t, source["actor"][k]) for k, t in final["actor"].items() if k.startswith("eth_base."))
    assert final["learner"]["actor_updates"] > source["learner"]["actor_updates"]
    assert final["learner"]["model_updates"] > source["learner"]["model_updates"]
    assert final["learner"]["critic_updates"] > 0
    assert final["learner"]["nonfinite_steps"] == 0
    checkpoint_actor(final)
    print("PASS: final checkpoint", report)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--num-envs", type=int, default=128)
    cli = parser.parse_args()
    if cli.trained is None:
        with TemporaryDirectory() as temp:
            preflight(cli.source, Path(temp), cli.num_envs)
    else:
        verify_training(cli.source, cli.trained)
