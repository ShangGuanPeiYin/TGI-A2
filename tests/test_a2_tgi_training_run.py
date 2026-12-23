# Copyright (c) 2026-2027 zh
"""显式调用：python tests/test_a2_tgi_training_run.py 权重 配置 目录 [--restart-iteration 199868] [--stability | --formal]

首拍及重载须完全相同。稳定性从 V6 迁移或 TGI 续训开始，预热结束后再累计至少 600 秒和 30 轮，
检查全展开反传、真实接触标签、无跳步、无回滚与动作更新。正式预算 60000 轮。
"""
import argparse
import json
import math
from pathlib import Path

import torch
from mjlab.utils.torch import configure_torch_backends

from src.runtime import configure_cuda_libdevice
from agents.supermimic.interfaces import TaskState
from agents.supermimic.policy import Critic
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, LEG_CONTACT_FORCE, POSE
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN
from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor, predictor_weights
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner
from src.tasks.locomotion.go2_supermimic.rl.training import _resolve_task_config, launch_training

TASK = "Unitree-A2-SuperMimic-Course"
START, BUDGET = 192000, 60000


@torch.no_grad()
def prediction_report(runner):
    """在最新一拍回放按真实路线分桶。训练内诊断，不能替代独立评估。"""
    replay, wm = runner.replay, runner.model
    slot = (replay.clock - 1) % replay.capacity
    state = replay.states.index(slot)
    target = TaskState.from_flat(runner._final_states[slot], replay.states.widths)
    origin = state.context[:, CONTEXT_ORIGIN]
    family, row = runner.task.surface.route_indices(origin)
    rise = runner.env.terrain_curriculum.rises[row]
    near = (family >= 2) & (state.physical[:, POSE.start] - origin[:, 0] >= .45)
    S = wm.geometry.state(state)
    inputs = wm._inputs(state, S, replay.actions[slot])
    actual = wm.geometry.state(target)
    z = wm.in_norm(wm.inputs(*inputs[:-1]))
    y = wm.out_norm(wm.targets(S, actual))
    forecast, _, _, logits, _, peak = wm._contact_step(*inputs)
    errors = wm.state_error(forecast, actual) / torch.maximum(wm.out_norm.std(), wm.floor)
    fields = dict(input_z2=z.square(), target_z2=y.square(), one_step_mse=errors.square(),
                  contact_disagreement=((logits >= 0) != target.physical[:, CONTACT_FOUND].bool()).float(),
                  leg_peak_mae_n=(peak.relu() - target.physical[:, LEG_CONTACT_FORCE]).abs())
    for name, valid in (("low", near & (rise <= .11)), ("high", near & (rise >= .17))):
        if valid.any():
            report = {k: float(v[valid].mean()) for k, v in fields.items()}
            assert all(map(math.isfinite, report.values()))
            print("PREDICTION", runner.iteration, name, int(valid.sum()), json.dumps(report), flush=True)


def validate(runner, args, directory, stability):
    old = runner.load(args.resume, continue_run=True)
    runner.configure_logging(target_iteration=args.max_iterations, log_interval=1)
    assert runner.iteration == old["iteration"]
    assert (runner.config.lr_restart_iteration <= runner.iteration < args.max_iterations if "tgi" in old else runner.iteration == START)
    assert runner.learner.policy_start == START + 300
    assert runner.learner.actor_frozen_until == START + 300
    if runner.iteration == runner.config.lr_restart_iteration and "tgi" in old:
        for offset, factor in ((0, 1.), (30000, .6875), (60000, .375), (0, 1.)):
            runner.learner.schedule(runner.iteration + offset)
            lr = runner.learner.actor_optimizer.param_groups[0]["lr"]
            assert math.isclose(lr, 1.6e-5 * factor)
            print("SCHEDULE", runner.iteration + offset, lr)
    runner.reset_collection()
    with torch.no_grad():
        # 部署默认读取 EMA，续训首拍须比较原始 Actor。
        source = checkpoint_actor({k: v for k, v in old.items() if k != "tgi"})[0].to(runner.device)
        assert torch.equal(runner.actor(runner.history), source(runner.history))
        torch.testing.assert_close(runner.task.foothold_predictor.state_dict(), predictor_weights(old), rtol=0, atol=0)
        torch.testing.assert_close(runner.critic.state_dict(), old["critic"], rtol=0, atol=0)
        original = torch.load(args.resume, map_location="cpu", weights_only=False)
        width = original["spec"]["privileged_dim"]
        if width != runner.spec.privileged_dim:
            baseline = Critic(width, runner.config.critic_hidden).to(runner.device)
            baseline.load_state_dict(original["critic"])
            features = runner.task.privileged(runner.current)
            assert features.shape[1] == width + 2
            assert torch.equal(baseline(features[:, :width].contiguous()), runner.critic(features))
            print("MIGRATION Actor and Critic exact", width, features.shape[1], flush=True)
        elif "reverse_pitch_brake" in original:
            from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_transfer import StallInput

            baseline = Critic(width, runner.config.critic_hidden).to(runner.device)
            baseline.net.network[0] = StallInput(baseline.net.network[0])
            baseline.load_state_dict(original["critic"])
            features = runner.task.privileged(runner.current)
            assert torch.equal(baseline(features), runner.critic(features))
            assert runner.actor.reverse_relief_extra == source.reverse_relief_extra
            print("MIGRATION Actor and Critic exact", width, features.shape[1], flush=True)
        del original
        course = runner.env.terrain_curriculum
        up, down = course.family_ids == 2, course.family_ids == 3
        assert up.any() and down.any() and not course.reverse[up].any() and course.reverse[down].all()
        print("RESTORED", course.schedule.targets(), "exact first action", flush=True)
    # 仅验证时检查实际回放来源，排除按候选分布或历史累计计数推断覆盖。
    coverage = {"starts": course.session_starts}
    def trace(owner, method, name, field):
        original = getattr(owner, method)
        counts = coverage[name] = torch.zeros_like(course.session_starts)

        def sample(*args, **kwargs):
            batch = original(*args, **kwargs)
            origin = getattr(batch, field).context[:, CONTEXT_ORIGIN]
            col, row = runner.task.surface.route_indices(origin)
            counts.view(-1).scatter_add_(0, col * course.map.rows + row, torch.ones_like(row))
            return batch
        setattr(owner, method, sample)

    trace(runner, "_model_batch", "wm", "initial")
    trace(runner.replay, "sample_seeds", "seeds", "state")
    seconds, updates = 0., 0
    with (directory / "metrics.jsonl").open("x") as stream:
        while True:
            metrics, = runner.learn(1)
            iteration = runner.iteration
            assert metrics["world_model_updates_delta"] == runner.config.wm_updates
            assert not metrics["nonfinite_steps"] and not metrics.get("guard/rollback")
            assert not metrics["value/real_critic_skipped_total"]
            assert not metrics["value/real_critic_skipped"] and not metrics.get("critic_skipped", 0)
            assert not metrics.get("control_skipped", 0) and not metrics["wm_skipped"]
            if (iteration - old["iteration"]) % 10 == 0:
                prediction_report(runner)
            keys = ["tgi/up_layouts_seen", "tgi/down_layouts_seen", "tgi/up_20cm_40_starts",
                    "tgi/down_20cm_40_starts", "tgi/end_force_mse", "tgi/end_contact_bce", "tgi/leg_peak_mse",
                    "value/real_critic_skipped", "value/real_critic_skipped_total", "Reward_Rate/foot_impact", "wm_loss", "tgi/state_mse", "tgi/force_mse", "tgi/load_bce", "value/real_return_loss",
                    "gait/flat_min_hz", "gait/flat_max_hz", "gait/down_peak_drop_mps", "gait/flat_absolute_power_w"]
            active = iteration > runner.learner.policy_start
            if active and metrics["control_enabled"]:
                assert metrics["control_updates_delta"] == 1
                keys += ["critic_skipped", "control_learning_rate", "actor_loss", "critic_loss", "control_grad_norm",
                         "tgi/event_share", "tgi/lr_objective", "tgi/sym_loss", "tgi/scan_coverage"]
                if updates:
                    seconds += sum(metrics[f"timing/window_{name}_seconds"]
                                   for name in ("collection", "world_model", "control"))
                updates += 1
            elif active:
                assert runner.last_fpm_report["published"] and runner.last_fpm_report["iteration"] == iteration
            else:
                assert metrics["control_updates_delta"] == 0
            record = {k: float(metrics[k]) for k in keys}
            assert all(map(math.isfinite, record.values()))
            assert runner.current.context[:, -39:].abs().sum() > 0
            print(json.dumps(dict(record, iteration=iteration, updates=updates, seconds=seconds,
                                  nonfinite_steps=metrics["nonfinite_steps"])), file=stream, flush=True)
            if not stability:
                # 首步单独验证完整反传，不把未预热的策略更新带入正式训练。
                report = runner.improve_policy(freeze_actor=True)
                print("PROBE", {k: float(v) for k, v in report.items()})
                assert all(torch.isfinite(v).all() for v in report.values() if torch.is_tensor(v))
                assert not runner.learner.nonfinite_steps and not report["critic_skipped"]
                break
            if updates >= 30 and seconds >= 600.:
                assert any(not torch.equal(p, old["actor"][k]) for k, p in runner.actor.named_parameters() if p.requires_grad)
                break
    for name, counts in coverage.items():
        print("COVERAGE", name, "up/down", counts[2:].tolist(), flush=True)
        if stability:
            assert (counts[2:, course.explore] > 0).all()
    if "tgi" in old:
        assert not torch.equal(runner.model.in_norm.mean, old["world_model"]["in_norm.mean"])
        assert runner.model.net[-1].weight[runner.model.motion_width:].abs().sum() > 0
    path = directory / f"model_{runner.iteration}.pt"
    with torch.no_grad():
        history = runner.history
        expected = runner.actor(history)
        features = runner.task.privileged(runner.current)
        expected_value = runner.critic(features)
        assert torch.isfinite(expected_value).all()
        runner.save(path)
        saved = runner.load(path, continue_run=True)
        assert torch.equal(expected, runner.actor(history))
        assert torch.equal(expected_value, runner.critic(features))
        assert runner.actor.pitch_brake and saved["reverse_pitch_brake"]
        assert runner.learner.policy_start == START + 300
        deployed = checkpoint_actor(saved)[0].to(runner.device)
        for name, param in deployed.named_parameters():
            if name in runner._ema:
                assert torch.equal(param, runner._ema[name])
        assert torch.equal(runner.env.terrain_curriculum.sgs.count, saved["go2_task"]["curriculum"]["terrain"]["sgs"][0])
        torch.testing.assert_close(runner.model.state_dict(), saved["world_model"], rtol=0, atol=0)
    print("PASS TGI", iteration, updates, seconds, torch.cuda.max_memory_allocated(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart-iteration", type=int, default=START,
                        help="Cosine schedule origin in the supplied configuration")
    for name in ("source", "config", "directory"):
        parser.add_argument(name, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stability", action="store_true")
    modes.add_argument("--formal", action="store_true")
    opts = parser.parse_args()
    configure_cuda_libdevice()
    configure_torch_backends()
    args = SuperMimicTrainConfig(resume=opts.source, task_config=opts.config, num_envs=4096, seed=27,
                                continue_run=True, max_iterations=opts.restart_iteration + BUDGET, device="cuda:0",
                                log_root=opts.directory, run_name="a2_tgi_reverse")
    cfg, _, _ = _resolve_task_config(TASK, args)
    assert cfg.terrain.course_v6 and cfg.terrain.tgi and cfg.algo.horizon == 32
    assert cfg.algo.lr_restart_iteration == opts.restart_iteration and cfg.algo.lr_decay_iterations == BUDGET
    if opts.restart_iteration != START:
        saved = torch.load(opts.source, map_location="cpu", weights_only=False)
        assert "tgi" in saved and opts.restart_iteration <= saved["iteration"] < args.max_iterations
        assert cfg.domain_randomization.enabled and cfg.noise.add_noise
        del saved
    if opts.formal:
        return launch_training(TASK, args)
    opts.directory.mkdir()
    runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=opts.directory, initialize_eth=False)
    try:
        validate(runner, args, opts.directory, opts.stability)
    finally:
        runner.close()
        runner.env.close()


if __name__ == "__main__":
    main()
