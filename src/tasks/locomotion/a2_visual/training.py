# Copyright (c) 2026-2027 zh
"""A2 联合训练与独立感知评估。显式指定专家库、设备、规模、预算与新输出目录。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from ..a2_stairs.route import Failure, M, Phase
from .course import LEVELS, ROUND
from .environment import Environment
from .expert import ExpertBank
from .learning import VisualConfig, settings
from .policy import PerceptivePolicy
from .runner import FORMAT, Runner
from .supervision import PDWindows


def _options():
    p = argparse.ArgumentParser()
    p.add_argument("--expert", required=True, type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--num-envs", type=int, required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=623001)
    return p


def train_parser():
    p = _options()
    p.add_argument("--max-iterations", type=int, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--pd-windows", type=Path, help="Real PD windows for TGI supervision")
    p.add_argument("--calibrate-wm", type=int, default=0, help="Only this many extra TGI updates, no policy update")
    p.add_argument("--horizon", type=int, choices=(8, 16, 32), default=32)
    p.add_argument("--microbatch", type=int, default=64)
    p.add_argument("--cpu-replay", action="store_true", help="Keep replay in host RAM, transfer sampled batches only")
    p.add_argument("--gate-interval", type=int, default=500)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--courses", type=int, choices=range(4), nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--levels", type=int, nargs=4, choices=range(len(LEVELS)), default=[0] * 4)
    p.add_argument("--period", type=int, choices=range(3), default=0)
    p.add_argument("--practice", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Small networks without warm-up; wiring check only")
    mode.add_argument("--probe", action="store_true", help="One full-size iteration without warm-up; no resume")
    mode.add_argument("--validate", action="store_true", help="At least 600 s and successful post-warmup updates")
    return p


def _setup(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "options.json").open("x") as file:
        json.dump(vars(args), file, default=str, indent=2)
    return ExpertBank.load(args.expert, args.device)


def training_signature(args, bank):
    missing = (~bank.available).nonzero().tolist()
    if not args.smoke and (missing or sorted(args.courses) != list(range(4))):
        raise ValueError(f"Training requires four courses and a complete MPC bank. Missing levels: {missing}")
    return dict(expert=str(args.expert.resolve()), lengths=bank.lengths.tolist(), geometry=bank.geometry.tolist(),
                clips=[p.name for p in sorted(args.expert.glob("*.npz"))], courses=args.courses, levels=args.levels,
                period=args.period, seed=args.seed, num_envs=args.num_envs, practice=args.practice,
                smoke=args.smoke, probe=args.probe, gate_interval=args.gate_interval,
                backend=torch.device(args.device).type)


def _fit(args, env, experiment):
    config = settings(args.horizon, smoke=args.smoke, probe=args.probe)
    runner = Runner(env, config, microbatch=args.microbatch, cpu_replay=args.cpu_replay)
    if args.pd_windows:
        pd = PDWindows(args.pd_windows, env, config, args.expert)
        experiment["pd_windows"] = pd.signature
        if args.practice:
            env.attach_pd_windows(pd.data)
    first_time = False
    if args.resume:
        first_time = runner.resume(args.resume, experiment, calibrating=bool(args.calibrate_wm))
    else:
        env.reset()
    if args.pd_windows:
        runner.attach_pd(pd, first_time=first_time)
    if not args.calibrate_wm and args.max_iterations <= runner.iteration:
        raise ValueError("Maximum iteration must exceed the resume cursor")
    with (args.output / "config.json").open("x") as file:
        json.dump(dict(experiment=experiment, spec=asdict(env.task.spec), algorithm=asdict(config),
                       initial_decoder_bias=runner.initial_bias, execution=asdict(runner.learner.execution)),
                  file, indent=2)
    print("START", json.dumps(experiment), "iteration", runner.iteration, flush=True)
    initial = runner.iteration
    before = runner.learner.state_dict()
    seconds = 0.
    with (args.output / "metrics.jsonl").open("x") as log:
        if args.calibrate_wm:
            start = time.monotonic()
            for metrics in runner.calibrate(args.calibrate_wm):
                metrics["calibration_seconds"] = time.monotonic() - start
                print(json.dumps(metrics, allow_nan=False), file=log, flush=True)
            runner.save_calibration(args.resume, args.output, experiment)
            return metrics
        while runner.iteration < args.max_iterations:
            start = time.monotonic()
            metrics = runner.train_iteration()
            i = runner.iteration
            # 计入模型和价值的真实梯度更新，排除物理采集、首次编译、各网络建态与存盘。
            duration = time.monotonic() - start
            if i not in (initial + 1, config.warmup_iterations + 1, runner.learner.actor_frozen_until + 1):
                seconds += metrics["update_seconds"]
            if args.probe and env.device.type == "cuda":
                metrics.update(cuda_peak_allocated=torch.cuda.max_memory_allocated(env.device),
                               cuda_peak_reserved=torch.cuda.max_memory_reserved(env.device),
                               cuda_free=torch.cuda.mem_get_info(env.device)[0])
            if i % args.gate_interval == 0:
                metrics["gate_total_success"] = env.curriculum.counts.tolist()
                metrics["gate_levels"] = list(env.curriculum.levels)
                env.promote()
            metrics.update(train_seconds=seconds, iteration_seconds=duration,
                           period=env.curriculum.period, levels=env.curriculum.levels)
            line = json.dumps(metrics, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            if metrics["nonfinite_steps"]:
                raise FloatingPointError("Nonfinite learner update")
            updated = all(metrics[k] > before[k] for k in ("model_updates", "actor_updates", "critic_updates"))
            passed = updated and seconds >= 600.
            end = i == args.max_iterations or (args.validate and passed)
            if end or i % args.save_interval == 0:
                runner.save(args.output, experiment)
            if end:
                break
    if not updated or (not (args.smoke or args.probe) and not passed):
        raise RuntimeError("Budget ended before the required training duration or updates")
    return metrics


def train_main(argv):
    args = train_parser().parse_args(argv)
    if args.calibrate_wm and (args.calibrate_wm < 0 or not args.pd_windows or not args.resume
                              or args.probe or args.validate):
        raise ValueError("Calibration requires a resume checkpoint, PD windows and a positive step count")
    if args.probe and (args.resume or args.max_iterations != 1):
        raise ValueError("A probe requires exactly one iteration and no resume")
    if min(args.max_iterations, args.save_interval, args.gate_interval) <= 0:
        raise ValueError("Iteration budget, gate and save intervals must be positive")
    bank = _setup(args)
    experiment = training_signature(args, bank)
    env = Environment(args.num_envs, args.device, args.seed, bank=bank, training=True, practice=args.practice,
                      courses=args.courses, levels=args.levels, period=args.period)
    try:
        record = _fit(args, env, experiment)
    finally:
        env.close()
    saved = torch.load(args.output / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
    if (saved["experiment"] != experiment or saved["iteration"] != record["iteration"]
            or not all(torch.isfinite(v).all() for k in ("model", "actor", "critic") for v in saved[k].values())):
        raise RuntimeError("Invalid final training snapshot")
    label = "smoke" if args.smoke else "probe" if args.probe else "training"
    print("PASS", "model calibration" if args.calibrate_wm else label, record["iteration"], flush=True)


@torch.no_grad()
def evaluate(env, policy):
    """只记每一行首次自然起步至终态的真实数据，后续自动重置不起作用。"""
    env.reset()
    task = env.task
    active = torch.ones(env.n, dtype=torch.bool, device=env.device)
    terminal = torch.zeros_like(task.route(env.state))
    limit = int(task.route(env.state)[:, M.LIMIT].max()) + 1
    for _ in range(limit):
        action = policy(env.history, task.map_tensor(env.state))
        final, _, done = env.step(action)
        finished = active & done
        terminal[finished] = task.route(final)[finished]
        active = active & ~done
        if not active.any():
            break
    if active.any():
        raise RuntimeError("Environment did not terminate at its configured route limit")
    return [dict(phase=Phase(int(row[M.PHASE])).name, failure=Failure(int(row[M.FAIL])).name,
                 up=int(row[M.UP]), down=int(row[M.DOWN]), steps=int(row[M.CLOCK]),
                 success=row[M.PHASE] == Phase.SUCCESS and row[M.FAIL] == Failure.NONE)
            for row in terminal.tolist()]


def evaluate_main(argv):
    p = _options()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--level", type=int, choices=range(len(LEVELS)), default=11)
    args = p.parse_args(argv)
    bank = _setup(args)
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if data["format"] != FORMAT or "perception" not in data:
        raise ValueError("Specify a standalone model_<iteration>.pt")
    env = Environment(args.num_envs, args.device, args.seed, bank=bank, training=False,
                      courses=(ROUND,), levels=(0, 0, 0, args.level))
    try:
        if data["spec"] != asdict(env.task.spec):
            raise ValueError("Evaluation observation or action layout changed")
        policy = PerceptivePolicy(env.task.spec, VisualConfig(**data["config"]))
        policy.load_state_dict(data["perception"])
        rows = evaluate(env, policy.to(env.device).eval())
    finally:
        env.close()
    # 无扰动的平行副本用于复核一致性，不是独立环境随机试验。
    result = dict(level=args.level, seed=args.seed, iteration=data["iteration"], smoke=data["experiment"]["smoke"],
                  distinct_initial_conditions=1,
                  probe=data["experiment"]["probe"],
                  total=len(rows), success=sum(row["success"] for row in rows), episodes=rows)
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
