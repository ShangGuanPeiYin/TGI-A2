# Copyright (c) 2026-2027 zh
"""显式校验迁移、128 环境回放 300 步、单轮更新和再加载。
用法：PYTHONPATH=. python tests/test_a2_v2_migration.py <model_60000.pt> --v3
"""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from agents.supermimic.interfaces import append_history
from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor, predictor_weights
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner
from src.tasks.locomotion.go2_supermimic.rl.training import _resolve_task_config


@torch.no_grad()
def check_rollout(runner, data):
    task, env = runner.task, runner.env
    runner.reset_collection()
    state, history = runner.current, runner.history
    old = checkpoint_actor(data)[0].to(runner.device)
    action = old(history)
    assert torch.equal(action, runner.actor(history))
    v3 = task.cfg.terrain.course_v3
    runner.actor.set_v2_progress(1, v3=v3)
    jump = .25 * (runner.actor(history) - action).abs().max().item()
    assert jump < 1e-5
    if v3:
        runner.actor.set_v2_progress(1000, v3=True)
        torch.testing.assert_close(.25 * runner.actor.residual_limit, action.new_tensor([.22, .48, .58] * 4))
    runner.actor.set_v2_progress(0, v3=v3)
    print(f"Initial error=0, first ramp change={jump:.3g} rad")
    imagined, frames, ground = state, history, task.prepare_imagination(state)
    for _ in range(8):
        imagined, frames, reward, failure, _, ground = runner.learner.imagination._step(imagined, frames, ground)
        assert torch.isfinite(reward + failure).all()
        assert torch.equal(imagined.memory[:, task.map_memory], state.memory[:, task.map_memory])
    print("Eight imagined steps reused the map")
    peak = torch.zeros(2, device=runner.device)
    stairs = env.terrain_curriculum.groups >= 2
    for _ in range(300):
        frame = history[:, -1]
        action = runner.actor(history)
        result = env.step(action, decision_frame=frame)
        terms = task.reward_terms(state, action, result.final_state, result.terminated.float(), frame)
        expected = task.dt * sum(getattr(task.cfg.reward.scales, k) * v for k, v in terms.items())
        torch.testing.assert_close(result.reward, expected)
        for value in (expected, action, result.final_state.data, result.next_state.data, history):
            assert torch.isfinite(value).all()
        process = torch.stack((terms["stair_height_progress"], terms["rear_edge_clearance"]))
        assert (process[:, ~stairs] == 0).all()
        peak = torch.maximum(peak, process.amax(1))
        state = result.next_state
        obs = task.observe(state, noisy=True)
        done = result.truncated | result.terminated
        history = torch.where(done[:, None, None], obs[:, None], append_history(history, obs))
    print("Physical reward replay, 38400 transitions, stair term maxima", peak.tolist())
    assert (peak > .01).all()


def verify(runner, resume, directory):
    v3 = runner.task.cfg.terrain.course_v3
    data = runner.load(resume, continue_run=True, reset_critic=not v3)
    learner = runner.learner
    for module, saved in ((runner.model, data["world_model"]), (runner.actor, data["actor"]),
                          (runner.task.foothold_predictor, predictor_weights(data))):
        assert all(torch.equal(tensor, saved[key]) for key, tensor in module.state_dict().items())
    same_critic = all(torch.equal(v, data["critic"][k]) for k, v in runner.critic.state_dict().items())
    assert same_critic == v3
    if v3:
        assert not learner.model_optimizer.state
        for opt in (learner.model_optimizer, learner.critic_optimizer):
            assert math.isclose(opt.param_groups[0]["lr"], 1.5e-4)
        print("Actor, critic, WM and FPM match; all Adam states empty")
    assert not learner.actor_optimizer.state and not learner.critic_optimizer.state
    rates = ((60000, 0.), (60200, 2.5e-5), (85000, 8e-6)) if v3 else ((30000, 0.), (30300, 3e-5), (60000, 9e-6))
    for iteration, expected in rates:
        learner.schedule(iteration)
        assert math.isclose(learner.actor_optimizer.param_groups[0]["lr"], expected, rel_tol=.001)
    learner.schedule(runner.iteration)
    check_rollout(runner, data)
    runner.reset_collection()
    runner.configure_logging(target_iteration=runner.iteration + 1)
    metrics = runner.learn(1)[0]
    assert metrics["nonfinite_steps"] == 0
    for name in ("control_updates_delta", "world_model_updates_delta", "critic_updates_delta"):
        assert metrics[name] > 0
    assert all(torch.isfinite(p).all() for net in (runner.actor, runner.model, runner.critic)
               for p in net.parameters())
    dest = Path(directory) / f"model_{runner.iteration}.pt"
    runner.save(dest)
    limit = runner.actor.residual_limit.clone()
    saved = runner.load(dest, continue_run=True)
    assert torch.equal(limit, runner.actor.residual_limit)
    assert runner.learner.actor_optimizer.state and runner.learner.model_optimizer.state and runner.learner.critic_optimizer.state
    actor = checkpoint_actor(saved)[0].to(runner.device)
    assert torch.equal(actor.residual_limit, runner.actor.residual_limit)
    print("PASS: migration, schedule, replay, one update and resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--v3", action="store_true")
    cli = parser.parse_args()
    stage = dict(a2_v3_start=60000) if cli.v3 else dict(reset_critic=True, a2_v2_start=30000)
    args = SuperMimicTrainConfig(resume=cli.checkpoint, num_envs=128, continue_run=True, **stage)
    cfg, resume, _ = _resolve_task_config("Unitree-A2-SuperMimic-Course", args)
    with TemporaryDirectory() as directory:
        runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=directory, initialize_eth=False)
        try:
            verify(runner, resume, directory)
        finally:
            runner.close()
            runner.env.close()
