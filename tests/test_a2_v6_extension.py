# Copyright (c) 2026-2027 zh
"""内容：核对 A2 V6 续训的初始策略、正向上楼和倒退下楼回放、学习率和单轮更新。

稳定性模式从原检查点单独续跑，逐轮核对指标和更新；首轮后累计训练至少 600 秒。
要求无非有限值、异常跳步或回滚，策略确实更新且步频、下落速度和功率可用。

用法：
    PYTHONPATH=. python tests/test_a2_v6_extension.py <V6权重> <新task_config.json> <保存试验目录>
    PYTHONPATH=. python tests/test_a2_v6_extension.py <V6权重> <新task_config.json> <独立验证目录> --stability
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

import torch
from mjlab.utils.torch import configure_torch_backends

from agents.supermimic.interfaces import append_history
from src.runtime import configure_cuda_libdevice
from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import absolute_joint_power
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor, predictor_weights
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner
from src.tasks.locomotion.go2_supermimic.rl.training import _resolve_task_config


ORIGIN, END = 169250, 229500
LOSSES = ("actor_loss", "wm_loss", "critic_loss", "real_reward", "value/real_return_loss")
LEARNING_RATES = ("control_learning_rate", "critic_learning_rate", "world_model_learning_rate")
GAIT = ("gait/flat_frequency_hz", "gait/flat_absolute_power_w")
MONITOR = ("gait/flat_min_hz", "gait/flat_max_hz", "gait/down_min_hz", "gait/down_max_hz",
           "gait/down_peak_drop_mps", "gait/down_drop_over_1_frame_rate")
TIMES = ("timing/window_collection_seconds", "timing/window_world_model_seconds", "timing/window_control_seconds")
UPDATES = ("control_updates_delta", "world_model_updates_delta", "critic_updates_delta")


def check_rates(runner, iteration):
    cfg, learner = runner.config, runner.learner
    progress = (iteration - ORIGIN) / (END - ORIGIN)
    rate = cfg.learning_rate * (cfg.lr_final_frac + (1. - cfg.lr_final_frac) * (1. + math.cos(math.pi * progress)) / 2.)
    for optimizer, expected in ((learner.actor_optimizer, rate * cfg.actor_lr_scale),
                                (learner.model_optimizer, rate), (learner.critic_optimizer, rate)):
        for group in optimizer.param_groups:
            assert math.isclose(float(group["lr"]), expected, rel_tol=1e-6), (iteration, group["lr"], expected)
    print("LR", iteration, "actor", rate * cfg.actor_lr_scale, "model and critic", rate)


def check_restore(runner, checkpoint):
    assert checkpoint["a2_v6"] and runner.actor.reverse_course
    for key in ("iteration", "real_steps", "imagined_steps"):
        assert getattr(runner, key) == checkpoint[key]
    for module, weights in ((runner.actor, checkpoint["actor"]), (runner.model, checkpoint["world_model"]),
                            (runner.critic, checkpoint["critic"]), (runner.task.foothold_predictor, predictor_weights(checkpoint))):
        torch.testing.assert_close(module.state_dict(), weights, rtol=0., atol=0.)
        assert all(torch.isfinite(value).all() for value in weights.values())
    restored = runner.learner.state_dict()
    for name in ("actor", "model", "critic"):
        assert restored[name + "_updates"] == checkpoint["learner"][name + "_updates"]
        assert restored[name]["state"]
        # 非融合 Adam 的步数可在 CPU，动量和计数仍须逐值一致。
        torch.testing.assert_close(restored[name]["state"], checkpoint["learner"][name]["state"],
                                   rtol=0., atol=0., check_device=False)
    check_rates(runner, runner.iteration)


@torch.no_grad()
def replay(runner, checkpoint):
    runner.reset_collection()
    state, history, task = runner.current, runner.history, runner.task
    source = checkpoint_actor(checkpoint)[0].to(runner.device)
    assert torch.equal(runner.actor(history), source(history))
    course = runner.env.terrain_curriculum
    # 倒退组含平地复习，仅用真实楼梯行核对方向及首段落足。
    up, down = course.family_ids == 2, course.family_ids == 3
    if task.cfg.terrain.posture_course:
        assert course.schedule.targets() == [4, 4] and (course.levels[up | down] == 4).all()
        assert course.target_levels.tolist() == [4, 4] and course.layouts[4] == (6,)
        assert (state.command[up, 0] >= .30).all() and (state.command[up, 0] <= .40).all()
        assert (state.command[down, 0] >= -.30).all() and (state.command[down, 0] <= -.24).all()
        assert runner.actor.reverse_residual == checkpoint["reverse_residual"]
    assert up.any() and down.any() and not course.reverse[up].any() and course.reverse[down].all()
    facing, vx = task.yaw(state).cos(), state.command[:, 0]
    assert ((facing[up] > .99) & (vx[up] > 0.)).all()
    assert ((facing[down] < -.99) & (vx[down] < 0.)).all()
    start = task.world_position(state)
    alive = up | down
    # 独立物理回放期间不拟合网络。按固定平地对照行记录每足平均承重次数和绝对关节功率。
    flat = course.flat_control
    events = torch.zeros(4, device=runner.device)
    power = torch.zeros((), device=runner.device)
    saturated = torch.zeros(3, device=runner.device)
    reverse_samples = torch.zeros((), device=runner.device)
    steps = 256
    for _ in range(steps):
        action = runner.actor(history)
        # 只统计首回合梯段上的负向指令，按髋、大腿和小腿各四个关节汇总。
        active = down & alive & course.first_flight
        saturated += ((runner.actor.moe_action(history).tanh().abs() >= .95).view(-1, 4, 3)
                      & active[:, None, None]).sum((0, 1))
        reverse_samples += active.sum() * 4
        result = runner.env.step(action, decision_frame=history[:, -1])
        final = result.final_state
        assert torch.isfinite(final.data).all() and torch.isfinite(result.reward).all() and torch.isfinite(action).all()
        events += (task.support_latch(final) & ~task.support_latch(state))[flat].float().mean(0)
        power += absolute_joint_power(final.physical[flat]).mean()
        state = result.next_state
        obs = task.observe(state, noisy=True)
        done = result.terminated | result.truncated
        alive &= ~done
        history = torch.where(done[:, None, None], obs[:, None], append_history(history, obs))
    # 两方向都向世界 +X 推进。只计首回合中已有踏板承重且机身高度按预期变化的样本。
    dx, _, dz = (task.world_position(state) - start).unbind(-1)
    advanced = alive & course.first_flight & (dx > 0.)
    stairs = dict(up_rows=int(up.sum()), down_rows=int(down.sum()),
                  up_advanced=int((advanced & up & (dz > 0.)).sum()),
                  down_advanced=int((advanced & down & (dz < 0.)).sum()))
    assert stairs["up_advanced"] and stairs["down_advanced"], stairs
    assert reverse_samples > 0
    stairs["reverse_saturation_rate"] = (saturated/reverse_samples).tolist()
    print("First-flight stair samples", stairs)
    hz = events / (steps * task.dt)
    power /= steps
    assert torch.isfinite(hz).all() and (hz > 0.).all() and torch.isfinite(power) and power > 0.
    print("Replay frames", steps, "flat frequency Hz", hz.tolist(), "flat absolute power W", power.item())
    runner.reset_collection()
    return dict(frames=steps, flat_frequency_hz=hz.tolist(), flat_absolute_power_w=power.item(), **stairs)


def checked_metrics(metrics, extra=(), *, refit=False):
    # 发布新落足预测器时会清空策略采样历史，该轮只有真实价值和世界模型更新。
    skipped = ("nonfinite_steps", "wm_skipped") + (() if refit else ("critic_skipped", "control_skipped"))
    losses = tuple(k for k in LOSSES if not refit or k not in ("actor_loss", "critic_loss"))
    names = ("iteration", "metrics/window_iterations") + skipped + losses + LEARNING_RATES + GAIT + UPDATES + extra
    record = {name: metrics[name] for name in names}
    assert all(math.isfinite(v) for v in record.values()), record
    assert all(record[k] == 0 for k in skipped) and not metrics.get("guard/rollback"), record
    assert record["metrics/window_iterations"] == 1 and metrics["control_enabled"] == int(not refit), record
    assert all(record[k] > 0 for k in LEARNING_RATES), record
    # 本次配置每轮真实价值和想象价值各更新 2×2 次，换代轮仅更新真实价值。
    assert tuple(record[k] for k in UPDATES) == ((0, 4, 4) if refit else (1, 4, 8)), record
    return record


def run_stability(runner, old, directory):
    start = old["iteration"]
    runner.configure_logging(target_iteration=END, log_interval=1)
    records, seconds = [], 0.
    with (directory / "stability.jsonl").open("x", encoding="utf-8") as stream:
        while len(records) < 30 or seconds < 600.:
            assert runner.iteration < END
            metrics, = runner.learn(1)
            assert metrics["iteration"] == runner.iteration == start + len(records) + 1
            refit = not metrics["control_enabled"]
            if refit:
                report = runner.last_fpm_report
                assert report["iteration"] == runner.iteration and report["published"]
            record = checked_metrics(metrics, MONITOR + TIMES + ("perception/fpm_touchdown_labels",), refit=refit)
            assert not refit or (runner.replay.policy_size == 0 and record["perception/fpm_touchdown_labels"] > 0)
            assert all(0 <= record[f"gait/{group}_min_hz"] <= record[f"gait/{group}_max_hz"]
                       for group in ("flat", "down")), record
            assert record["gait/down_peak_drop_mps"] >= 0 and 0 <= record["gait/down_drop_over_1_frame_rate"] <= 1
            # 仅累计正式采集和学习的设备计时，排除预填、首轮编译及指标写盘。
            elapsed = sum(record[k] for k in TIMES)
            assert elapsed > 0
            if records:
                seconds += elapsed
            record.update(fpm_refit=refit, effective_training_seconds=seconds)
            records.append(record)
            line = json.dumps(record, allow_nan=False)
            print(line, file=stream, flush=True)
            print("STABILITY", line, flush=True)
    assert any(not torch.equal(p, old["actor"][k]) for k, p in runner.actor.named_parameters() if p.requires_grad)
    for module in (runner.actor, runner.model, runner.critic, runner.task.foothold_predictor):
        assert all(torch.isfinite(p).all() for p in module.parameters())
    runner.save(directory / f"model_{runner.iteration}.pt")
    summary = dict(start_iteration=start, final_iteration=runner.iteration, seed=27, num_envs=runner.env.num_envs,
                   effective_training_seconds=seconds, records=records)
    (directory / "stability.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print("PASS: V6 extension stability", runner.iteration, seconds, flush=True)


def preflight(path, config, directory, *, stability=False):
    start = int(path.stem.split("_")[-1])
    args = SuperMimicTrainConfig(resume=path, task_config=config, num_envs=4096, seed=27, continue_run=True,
                                reset_critic=False, max_iterations=END)
    cfg, resume, _ = _resolve_task_config("Unitree-A2-SuperMimic-Course", args)
    assert cfg.terrain.v5_full and cfg.terrain.course_v6
    assert cfg.algo.schedule_start == 110000 and cfg.algo.lr_restart_iteration == ORIGIN
    assert cfg.runner.max_iterations == END and cfg.algo.lr_decay_iterations == END - ORIGIN
    assert cfg.env.num_envs == 4096 and cfg.env.seed == 27
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "task_config.json").exists():
        raise FileExistsError("Use a separate validation directory to preserve existing snapshots")
    if stability:
        configure_cuda_libdevice()
        configure_torch_backends()
    runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=directory, initialize_eth=False)
    try:
        old = runner.load(resume, continue_run=True, reset_critic=False)
        assert runner.iteration == start and runner.learner.actor_frozen_until < start
        check_restore(runner, old)
        if stability:
            return run_stability(runner, old, directory)
        for iteration in ((start + END) // 2, END, start):
            runner.learner.schedule(iteration)
            check_rates(runner, iteration)
        report = replay(runner, old)
        runner.configure_logging(target_iteration=END)
        metrics, = runner.learn(1)
        assert runner.iteration == start + 1
        report["update"] = checked_metrics(metrics)
        assert any(not torch.equal(p, old["actor"][k]) for k, p in runner.actor.named_parameters() if p.requires_grad)
        saved = directory / f"model_{start + 1}.pt"
        with torch.no_grad():
            history = runner.history
            expected = runner.actor(history)
            runner.save(saved)
            current = runner.load(saved, continue_run=True, reset_critic=False)
            assert current["config"]["lr_restart_iteration"] == ORIGIN and current["iteration"] == start + 1
            check_restore(runner, current)
            if cfg.terrain.posture_course:
                assert runner.env.terrain_curriculum.schedule.targets() == [4, 4]
            assert torch.equal(expected, runner.actor(history))
            # 部署端须直接依靠检查点复现负指令的倍率，不能依赖训练器重算。
            reverse = history[history[:, -1, 42] < 0.]
            assert reverse.numel() > 0
            for iteration, mix in ((ORIGIN + 250, .5), (ORIGIN + 500, 1.)):
                runner.iteration = iteration
                runner._set_actor_progress()
                snapshot = runner._checkpoint_state()
                actor = checkpoint_actor(snapshot)[0].to(runner.device)
                assert math.isclose(actor.reverse_residual, .28) and actor.pace_mix == mix
                assert torch.equal(actor(reverse), runner.actor(reverse))
            print("PASS: reverse deployment at half and full pacing adjustment")
        (directory / "preflight.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        print("PASS: V6 extension, physical replay, one update and checkpoint reload", saved)
    finally:
        runner.close()
        runner.env.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stability", action="store_true")
    args = parser.parse_args()
    preflight(args.source, args.config, args.directory, stability=args.stability)
