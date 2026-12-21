# Copyright (c) 2026-2027 zh
"""
内容：
    装配Go2 SuperMimic训练、参数续训、独立产物目录和周期检查点保存。
"""

from __future__ import annotations

from dataclasses import asdict, fields
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml
from mjlab.utils.torch import configure_torch_backends

from agents.supermimic.config import ExecutionConfig, RUNNER_RUNTIME_FIELDS
from src.runtime import configure_compile_cache, configure_cuda_libdevice

from ..config.loading import (
    apply_settings as _apply_settings, read_settings as _read_settings,
)
from ..config.train_cfg import SuperMimicTrainConfig, TASK_MODES
from ..config.robots import config_for_robot, configure_a2_v2, configure_a2_v3, configure_a2_v4, configure_a2_v6, robot_for_task, robot_in_snapshot
from .runner import algorithm_config, make_go2_supermimic_runner


# ---------- 参数与任务配置 ----------

def _resolve_task_config(task_id: str, args: SuperMimicTrainConfig):
    resume = Path(args.resume).expanduser().resolve() if args.resume is not None else None
    source = Path(args.task_config).expanduser().resolve() if args.task_config is not None else None
    if source is None and resume is not None:
        source = resume.parent / "task_config.json"
    settings, snapshot = _read_settings(source) if source is not None else ({}, False)
    robot_name = robot_for_task(task_id)
    if (snapshot or "robot_name" in settings) and robot_in_snapshot(settings) != robot_name:
        raise ValueError(f"Configuration robot does not match task {task_id}")
    cfg = config_for_robot(robot_name)
    if source is not None:
        sections = set(cfg.to_dict())
        # 完整快照可能主动删去地形家族等字典键，恢复时不得补回默认内容。
        complete = snapshot or sections.issubset(settings)
        _apply_settings(cfg, settings, replace_mappings=complete)
    cfg.terrain.mode = TASK_MODES[task_id]
    if sum(v is not None for v in (args.a2_v2_start, args.a2_v3_start, args.a2_v4_start, args.a2_v6_start)) > 1:
        raise ValueError("Only one A2 migration stage can be selected")
    if args.a2_v2_start is not None:
        if resume is None or not args.continue_run or not args.reset_critic:
            raise ValueError("A2 V2 migration requires --resume, --continue-run True and --reset-critic True")
        configure_a2_v2(cfg, args.a2_v2_start)
    if args.a2_v3_start is not None:
        if resume is None or not args.continue_run or args.reset_critic:
            raise ValueError("A2 V3 migration requires --resume, --continue-run True and an intact critic")
        configure_a2_v3(cfg, args.a2_v3_start)
    if args.a2_v6_start is not None:
        if resume is None or not args.continue_run or not args.reset_critic:
            raise ValueError("V6 requires a V5 checkpoint, continue_run and reset_critic")
        configure_a2_v6(cfg, args.a2_v6_start)
        cfg.terrain.v6_reference = str(resume)
    if args.a2_v4_start is not None:
        if resume is None or not args.continue_run or not args.reset_critic:
            raise ValueError("A2 V4 migration requires --resume, --continue-run True and --reset-critic True")
        configure_a2_v4(cfg, args.a2_v4_start)
    if robot_name == "a2" and cfg.terrain.course_v4 and resume is None:
        raise ValueError("V4 training requires a V3 migration or a V4 resume checkpoint")
    if robot_name == "a2" and cfg.terrain.course_v2 and not args.continue_run:
        raise ValueError("A2 V2 training requires --continue-run True to preserve the schedule origin")
    for field, value in (("num_envs", args.num_envs), ("seed", args.seed)):
        if value is not None:
            setattr(cfg.env, field, value)
    if cfg.robot_name == "a2" and cfg.env.num_envs < 2:
        raise ValueError("A2 course training needs at least two environments (flat control and curriculum)")
    if args.model_only is not None or resume is None:
        enabled = not bool(args.model_only)
        cfg.runner.enable_control_updates = enabled
    for name in RUNNER_RUNTIME_FIELDS:
        value = getattr(args, name)
        if value is not None:
            setattr(cfg.runner, name, value)
    return cfg, resume, source


# ---------- 运行快照与训练装配 ----------

def _run_origin(task_id: str, args: SuperMimicTrainConfig, device: str, resume: Path | None, source: Path | None) -> dict:
    """收集命令、依赖版本与代码状态，供事件文本和params快照共同使用。"""
    root = Path(__file__).resolve().parents[5]
    workspace = {}
    for name, command in (("revision", ["git", "rev-parse", "HEAD"]),
                          ("status", ["git", "status", "--short"]),
                          ("diff", ["git", "diff", "HEAD", "--"])):
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=10, check=True)
        workspace[name] = result.stdout if name == "diff" else result.stdout.strip()
    return {"task_id": task_id, "started_at": datetime.now().astimezone().isoformat(),
            "arguments": asdict(args), "device": device, "resume_from": resume,
            "task_config_source": source, "command": list(sys.argv), "python": sys.version,
            "torch": torch.__version__,
            "triton_libdevice_path": os.environ.get("TRITON_LIBDEVICE_PATH"),
            "packages": {name: version(name) for name in ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "tensorboard")},
            "workspace": workspace}


def _promotion_counts(report):
    """按两档实测结果晋级。严格 Trot 继续用于 SGS、日志和终验。"""
    up = [r["clean_controlled"] if r["front_posture_passed"] else 0 for r in report["results"][:2]]
    return [up, report["counts"][1]]


def _log_descent(runner, name, result):
    """按路线和速度分别记录首回合指标，避免课程切换后混用分母。"""
    keys = ("rise", "speed", "success", "strict", "controlled", "episodes", "min_hz", "max_hz",
            "mean_peak_descent_mps", "peak_drop_over_1mps_rate", "slip", "tilt_failures",
            "clearance_failures", "lane_failures", "stalled", "rear_coverage")
    if "trot_pass" in result:
        keys += ("trot_pass", "leg_contact_episodes", "stair_min_hz", "stair_max_hz")
    runner.logger.add_scalars({f"eval/{name}/{key}": result[key] for key in keys}, runner.iteration)
    values = " ".join(f"{key}={result[key]:.5g}" for key in keys)
    print(f"[{name.upper()}] iteration={runner.iteration} {values}", flush=True)


def launch_training(task_id: str, args: SuperMimicTrainConfig) -> Path:
    """调用既有runner训练至目标轮次，周期保存检查点并返回独立产物目录。"""
    entry_started = time.perf_counter()
    if args.resume is None and (args.continue_run or args.reset_critic):
        raise ValueError("continue_run and reset_critic require a resume checkpoint")
    cfg, resume, source = _resolve_task_config(task_id, args)
    if cfg.robot_name == "a2":
        if not cfg.terrain.course_v6:
            raise ValueError("A2 training requires V6 reverse descent. Forward snapshots are for playback only.")
        if cfg.terrain.trot_course:
            from ..mdp.a2_course import TROT_SCALES
            if not cfg.terrain.posture_course or any(getattr(cfg.reward.scales, k) >= 0. for k in TROT_SCALES):
                raise ValueError("Stair trot requires the posture course and negative trot cost scales")
        if cfg.reward.scales.flat_front_shank >= 0. or cfg.reward.scales.up_leg_contact >= 0.:
            raise ValueError("V6 training requires ascent posture and leg contact penalties")
        if not .10 <= cfg.terrain.reverse_residual_max <= 1.:
            raise ValueError("Invalid reverse residual multiplier")
        if not (0. < cfg.reward.stair_gait_fraction <= 1. and 0. < cfg.reward.stair_slip_fraction <= 1.):
            raise ValueError("Stair cost multipliers must be in (0, 1]")
    runtime = cfg.runner
    device = str(torch.device(args.device))
    if torch.device(device).type == "cuda":
        configure_compile_cache()
        configure_cuda_libdevice()
    experiment = f"{cfg.robot_name}_supermimic" if args.experiment_name is None else args.experiment_name
    log_root = (Path(args.log_root).expanduser() / experiment).resolve()
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    if args.run_name:
        name += f"_{args.run_name}"
    log_dir = log_root / name
    log_dir.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    print(f"[INFO] Logging experiment in directory: {log_dir}", flush=True)
    print(f"[INFO] Training with: task={task_id}, device={device}, seed={cfg.env.seed}", flush=True)
    print(f"[INFO] Control updates enabled: {cfg.runner.enable_control_updates}", flush=True)
    execution = ExecutionConfig(**{field.name: getattr(runtime, field.name) for field in fields(ExecutionConfig)})
    runner = make_go2_supermimic_runner(cfg, device=device, log_dir=log_dir, execution=execution, initialize_eth=resume is None)
    timing, execution = runner.timing, runner.execution
    try:
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        timing.record_wall("initialization", time.perf_counter() - entry_started)
        print(f"[INFO] SuperMimic {cfg.algorithm} training: envs={cfg.env.num_envs}, "
              f"collect_avg={cfg.algo.collect_steps:g}, utd={1.0 / cfg.algo.collect_steps:g}, "
              f"wm_batch={cfg.algo.wm_batch}, imag_batch={cfg.algo.imag_batch}, "
              f"replay={cfg.algo.replay_capacity}, compile={cfg.algo.compile_imagination}, "
              f"imag_microbatch={execution.imag_microbatch}, critic_microbatch={execution.critic_microbatch}, "
              f"wm_compile={execution.wm_compile}, fused_adam={execution.fused_adam}, "
              f"cuda_graph={execution.cuda_graph}, detailed_timing={execution.detailed_timing}, "
              f"wm_bf16={execution.wm_bf16}, actor_bf16={execution.actor_bf16}, critic_bf16={execution.critic_bf16}, "
              f"timing_interval={execution.timing_interval}, metric_interval={execution.metric_interval}", flush=True)
        # 快照反映JSON与CLI覆盖后的实际配置，普通YAML类型便于直接查看和安全回读。
        origin = json.loads(json.dumps(_run_origin(task_id, args, device, resume, source), default=str))
        origin.update(seed=cfg.env.seed, num_envs=cfg.env.num_envs)
        params = log_dir / "params"
        params.mkdir()
        diff = origin["workspace"].pop("diff")
        origin["workspace"]["diff_file"] = "params/git.diff"
        (params / "git.diff").write_text(diff, encoding="utf-8")
        settings = cfg.to_dict()
        agent = {"algorithm": settings.pop("algorithm"), "config": asdict(algorithm_config(cfg)),
                 "execution": asdict(execution), "runner": settings.pop("runner")}
        settings.pop("algo")
        for filename, values in (("env.yaml", settings), ("agent.yaml", agent), ("run.yaml", origin)):
            (params / filename).write_text(yaml.safe_dump(values, sort_keys=False, allow_unicode=True), encoding="utf-8")
        runner.logger.add_text("run/origin", "```json\n" + json.dumps(
            origin, indent=2) + "\n```")
        if resume is not None:
            print(f"[INFO] Loading model checkpoint from: {resume}", flush=True)
            restore_started = time.perf_counter()
            try:
                runner.load(resume, continue_run=args.continue_run, reset_critic=args.reset_critic)
            finally:
                timing.record_wall("restore", time.perf_counter() - restore_started)
        starting_steps, starting_iteration = runner.real_steps, runner.iteration
        starting_prefill_steps = runner.prefill_real_steps
        target_iteration = runtime.max_iterations
        if target_iteration <= runner.iteration:
            raise ValueError(f"Target iteration {target_iteration} must exceed checkpoint iteration {runner.iteration}")
        runner.configure_logging(target_iteration=target_iteration, log_interval=runtime.log_interval)
        eth_training = bool(getattr(cfg.experiment, "eth_residual", False))
        if eth_training:
            from .a2_flat_evaluation import FLAT_BUDGET, INTERVAL, passing_report, v4_gait_passes, v5_gait_passes
            curriculum = runner.env.terrain_curriculum
            eval_device = device if cfg.experiment.flat_eval_device is None else cfg.experiment.flat_eval_device
            flat_reports = log_dir / "flat_evaluation"
            flat_reports.mkdir()

            def flat_report(checkpoint, branch, name):
                # 子进程隔离仿真场景、随机种子及 GPU 临时分配，训练轨迹不受评测重置干扰。
                output = flat_reports / f"{name}.json"
                script = Path(__file__).resolve().parents[5] / "scripts/evaluate_a2_flat.py"
                print(f"[FLAT] Starting held-out {branch} evaluation of {checkpoint.name}", flush=True)
                # V4 相邻考核使用不同初态组，同一组内仍严格配对。
                offset = 10000 * ((runner.iteration // INTERVAL) % 2) if cfg.terrain.course_v4 else 0
                subprocess.run([sys.executable, str(script), str(checkpoint), "--device", eval_device,
                                "--branch", branch, "--output", str(output), "--seed-offset", str(offset)], check=True)
                return json.loads(output.read_text(encoding="utf-8"))

            baseline = None
            if curriculum.flat_specialist and runner.iteration >= FLAT_BUDGET:
                raise ValueError("Flat specialist checkpoint has already exhausted its 3000-iteration budget")
            if cfg.terrain.course_v6:
                reverse_reports = log_dir / "reverse_evaluation"
                reverse_reports.mkdir()

                def reverse_report(checkpoint, mode, seed):
                    output = reverse_reports / f"{mode}_{runner.iteration}_{seed}.json"
                    script = Path(__file__).resolve().parents[5] / "scripts/evaluate_a2_v6.py"
                    subprocess.run([sys.executable, str(script), str(checkpoint), "--mode", mode,
                                    "--targets", *map(str, curriculum.schedule.targets()), "--device", eval_device,
                                    "--seed", str(seed), "--output", str(output)], check=True)
                    return json.loads(output.read_text())

        stop_reason = "budget"
        while runner.iteration < target_iteration:
            remaining = target_iteration - runner.iteration
            until_checkpoint = runtime.save_interval - runner.iteration % runtime.save_interval
            if eth_training:
                until_checkpoint = min(until_checkpoint, INTERVAL - runner.iteration % INTERVAL)
            learn_started = time.perf_counter()
            try:
                runner.learn(min(remaining, until_checkpoint))
            finally:
                timing.record_wall("learn_blocks", time.perf_counter() - learn_started)
            # 参考在塌缩护栏首次预警时跳过该保存点，不发布可疑策略检查点。
            final_v6 = eth_training and cfg.terrain.course_v6 and runner.iteration == target_iteration
            evaluation_due = eth_training and (runner.iteration % INTERVAL == 0 or final_v6)
            if runner._collapse_strikes == 0 or evaluation_due:
                checkpoint = log_dir / f"model_{runner.iteration}.pt"
                runner.save(checkpoint)
                print(f"[INFO] Saved checkpoint: {checkpoint}", flush=True)
            if evaluation_due:
                if cfg.experiment.route_tracking:
                    comparison = flat_report(checkpoint, "paired", f"paired_{runner.iteration}")
                    if cfg.terrain.course_v5:
                        passed = v5_gait_passes(comparison)
                        walk = comparison["actor"]["cases"]["0.5"]
                        print(f"[FLAT] 0.5 m/s: min_hz={min(walk['frequency_hz']):.3f}, max_hz={max(walk['frequency_hz']):.3f}, "
                              f"min_stride_m={min(walk['stride_length_m']):.3f}, "
                              f"absolute_power_w={walk['absolute_power_w']:.2f}", flush=True)
                    else:
                        passed = v4_gait_passes(comparison) if cfg.terrain.course_v4 else comparison["stair_gate_pass"]
                else:
                    if baseline is None:
                        baseline = flat_report(checkpoint, "eth", "frozen_eth")
                    report = flat_report(checkpoint, "actor", f"iteration_{runner.iteration}")
                    passed = passing_report(report, baseline)
                if curriculum.flat_specialist or cfg.terrain.course_v4:
                    curriculum.flat_eval_streak = curriculum.flat_eval_streak + 1 if passed else 0
                    if curriculum.flat_specialist and curriculum.flat_eval_streak >= 2:
                        curriculum.set_flat_specialist(False)
                        print(f"[FLAT] Mixed terrain unlocked at iteration {runner.iteration}", flush=True)
                    # 晋级状态也进入同轮检查点，续训保持已验证的课程进度。
                    runner.save(checkpoint)
                print(f"[FLAT] iteration={runner.iteration}, passed={passed}, "
                      f"streak={curriculum.flat_eval_streak}, specialist={curriculum.flat_specialist}", flush=True)
                if cfg.terrain.course_v6 and runner.iteration % 500 == 0:
                    targets = curriculum.schedule.targets()
                    report = reverse_report(checkpoint, "gate", 12000 + runner.iteration // 500 % 2)
                    # 保留原受控数用于对照；姿态不合格的速度组不能靠到达数晋级。
                    counts = _promotion_counts(report)
                    for sample in report["results"][:2]:
                        clean = sample["clean_controlled"]
                        passed = sample["front_posture_passed"]
                        name = f"up_{sample['speed']:g}"
                        values = dict(clean_controlled=clean, leg_contact_episodes=sample["leg_contact_episodes"],
                                      front_posture_passed=int(passed))
                        for i, leg in enumerate(("FL", "FR")):
                            values[f"{leg}_flat_rate"] = sample["front_shank_flat_rate"][i]
                            values[f"{leg}_dz_m"] = sample["front_shank_mean_dz_m"][i]
                        runner.logger.add_scalars({f"eval/{name}/{k}": v for k, v in values.items()}, runner.iteration)
                        print(f"[{name.upper()}] iteration={runner.iteration} {values}", flush=True)
                    if cfg.terrain.trot_course:
                        for r in report["results"]:
                            group = "up" if r["family"] == 2 else "down"
                            name = f"trot_{group}_{abs(r['speed']):.2f}"
                            values = {k: r[k] for k in ("trot_pass", "diagonal_rate", "under_two_rate", "four_rate",
                                      "pair_switches", "leg_contact_episodes", "stair_min_hz", "stair_max_hz",
                                      "max_foot_hz_p95", "hz_spread_p95", "over_hz", "spread_over_half",
                                      "switch_interval_s", "switch_cv", "overlap_40ms_rate", "mean_route_vx", "slip",
                                      "rise", "clearance_failures", "tilt_failures", "rear_coverage")}
                            runner.logger.add_scalars({f"eval/{name}/{k}": v for k, v in values.items()}, runner.iteration)
                            print(f"[{name.upper()}] iteration={runner.iteration} {values}", flush=True)
                    if curriculum.schedule.paced and runner.iteration % 2000 == 0:
                        for test in ("noisy", "lost_scan"):
                            diagnostic = reverse_report(checkpoint, test, report["seed"])
                            scores = [r["trot_pass"] for r in diagnostic["results"]]
                            print(f"[{test.upper()}] iteration={runner.iteration} counts={scores}", flush=True)
                    curriculum.update_reverse_schedule(counts)
                    runner.save(checkpoint)
                    print(f"[V6] rows={targets} counts={counts} controlled={report['counts']} next={curriculum.schedule.targets()} "
                          f"stale={curriculum.schedule.stale}", flush=True)
                    for sample in report["results"]:
                        if sample["family"] == 3:
                            _log_descent(runner, f"reverse_{abs(sample['speed']):g}", sample)
                    if runner.iteration % 1000 == 0:
                        mode = "long40" if curriculum.schedule.paced else "down40"
                        diagnostic = reverse_report(checkpoint, mode, 36117)
                        for name, sample in zip(("down40", "up40_nominal", "down40_nominal"), diagnostic["results"]):
                            _log_descent(runner, name, sample)
                # 训练覆盖完整预算。达标与停滞都只更新课程状态，末轮再做独立终验。
                if final_v6:
                    results = []
                    for seed in (30017, 40017):
                        results.append(reverse_report(checkpoint, "final", seed))
                        old = reverse_report(checkpoint, "reference", seed)
                        result = results[-1]
                        result["course_passed"] = all(curriculum.schedule.done) and curriculum.flat_eval_streak >= 2
                        result["passed"] &= result["course_passed"]
                        result["regression"] = []
                        # 原基准只跑首批路线，额外档位使用独立门槛，不按列表位置错配。
                        lookup = {(r["family"], r["row"], r["speed"]): r for r in result["results"]}
                        for base in old["results"]:
                            current = lookup[base["family"], base["row"], base["speed"]]
                            if current["family"] == 1 or (current["family"] == 2 and current["row"] == 14):
                                keep = base["success"] - current["success"] <= 3
                                result["regression"].append(dict(family=current["family"], row=current["row"],
                                                                 speed=current["speed"], passed=keep,
                                                                 baseline=base["success"], current=current["success"]))
                                result["passed"] &= keep
                        print(f"[FINAL] seed={seed} conditions={result['condition_passed']} "
                              f"course={result['course_passed']} passed={result['passed']}", flush=True)
                        verdict = reverse_reports / f"final_{runner.iteration}_{seed}.json"
                        verdict.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                    stop_reason = "stairs_passed" if all(r["passed"] for r in results) else "stairs_review"
                    print(f"[V6] {stop_reason}", flush=True)
                if curriculum.flat_specialist and runner.iteration >= FLAT_BUDGET:
                    print("[FLAT] Stopping after 3000 iterations without two successive qualifying evaluations", flush=True)
                    break
    finally:
        close_started = time.perf_counter()
        try:
            runner.close()
        finally:
            timing.record_wall("logger_close", time.perf_counter() - close_started)
            close_started = time.perf_counter()
            try:
                runner.env.close()
            finally:
                timing.record_wall("environment_close", time.perf_counter() - close_started)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    entry_seconds = time.perf_counter() - entry_started
    timing.record_wall("entry_total", entry_seconds)
    summary = timing.summary()
    added_steps = runner.real_steps - starting_steps
    prefill_steps = runner.prefill_real_steps - starting_prefill_steps
    training_steps = added_steps - prefill_steps
    summary["run"] = {
        "task_id": task_id, "seed": cfg.env.seed, "num_envs": cfg.env.num_envs,
        "stop_reason": stop_reason, "success": True, "start_iteration": starting_iteration, "target_iteration": runtime.max_iterations,
        "final_iteration": runner.iteration, "new_real_steps_including_prefill": added_steps,
        "new_prefill_real_steps": prefill_steps, "new_training_real_steps": training_steps,
        "entry_real_transitions_per_second": added_steps / entry_seconds,
        "entry_training_transitions_per_second": training_steps / entry_seconds,
        "runner_internal_seconds": runner.elapsed,
    }
    summary["scope"].update({
        "entry_total": "launch_training entry through logger/environment close and final target-device synchronization; excludes this summary write",
        "learn_blocks": "Inclusive host wall of runner.learn calls; includes prefill, setup and per-iteration logging, excludes outer checkpoint save",
        "save_total": "Inclusive checkpoint save wall; checkpoint_prepare contains payload assembly and atomic file save; do not sum parent and child",
        "process_wall": "Not measured here; the explicit training test launcher measures child-process wall externally",
        "transitions": "New steps subtract restored counters; entry_real_transitions_per_second includes prefill, entry_training_transitions_per_second excludes it",
    })
    (log_dir / "timing_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return log_dir
