# Copyright (c) 2026-2027 zh
"""验证迁移、倒退出生、真实与想象转移、保存续训，全程不更新策略。
用法：PYTHONPATH=. python tests/test_a2_v6_migration.py <V5权重> <预检目录>
"""
import sys
from pathlib import Path

import torch

from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner
from src.tasks.locomotion.go2_supermimic.rl.training import _resolve_task_config
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source


def preflight(path, output):
    args = SuperMimicTrainConfig(resume=path, num_envs=4096, seed=17, continue_run=True,
                                reset_critic=True, a2_v6_start=110000)
    cfg, resume, _ = _resolve_task_config("Unitree-A2-SuperMimic-Course", args)
    runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=output, initialize_eth=False)
    try:
        source = runner.load(resume, continue_run=True, reset_critic=True)
        for module, key in ((runner.model, "world_model"), (runner.actor, "actor")):
            assert all(torch.equal(v, source[key][k].to(v.device)) for k, v in module.state_dict().items())
        runner.reset_collection()
        state, history, task = runner.current, runner.history, runner.task
        course = runner.env.terrain_curriculum
        assert course.reverse.any() and (~course.reverse).any()
        assert torch.equal(course.reverse, task.yaw(state).cos() < 0)
        assert torch.equal(course.reverse, state.command[:, 0] < 0)
        print("Groups", course.groups.bincount().tolist(), "reverse", int(course.reverse.sum()))
        imagined, frames, ground = state, history, task.prepare_imagination(state)
        objective = 0.
        for _ in range(cfg.algo.horizon):
            imagined, frames, reward, failure, _, ground = runner.learner.imagination._step(imagined, frames, ground)
            assert torch.isfinite(reward + failure).all()
            assert torch.equal(course.reverse, imagined.command[:, 0] < 0)
            objective = objective + reward.mean()
        objective.backward()
        grads = [p.grad for p in runner.actor.policy_parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max() > 0 for g in grads)
        dest = output / "model_110000.pt"
        runner.save(dest)
        assert load_playback_source(dest).cfg.terrain.course_v6
        with torch.no_grad():
            action = runner.actor(history)
            result = runner.env.step(action, decision_frame=history[:, -1])
            assert torch.isfinite(result.reward).all()
            assert torch.equal(course.reverse, result.next_state.command[:, 0] < 0)
            course.update_reverse_schedule([[32, 32], [32, 32]])
            runner.load(dest, continue_run=True)
            assert course.schedule.streak == [0, 0]
            assert runner.actor.reverse_course
        print("PASS: V6 migration, heading, commands, gradients, physical step, reload")
    finally:
        runner.close()
        runner.env.close()


if __name__ == "__main__":
    preflight(Path(sys.argv[1]), Path(sys.argv[2]))
