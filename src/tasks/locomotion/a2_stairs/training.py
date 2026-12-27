# Copyright (c) 2026-2027 zh
"""单回合楼梯往返训练入口，共用评估口径，输出目录禁止覆盖。"""

import argparse
from dataclasses import asdict
import json
import time
import random

import numpy as np
from pathlib import Path

import torch

from .environment import Environment
from .evaluation import gate
from .learning import Runner


def train_main(args):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("supermimic_tgi",), required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-iterations", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--source", type=Path, help="Historical A2 V5 policy or standalone V6 TGI checkpoint")
    parser.add_argument("--dynamics-source", type=Path, help="V6 TGI dynamics and value prior for a V5 source")
    start.add_argument("--resume", type=Path, help="Training checkpoint (anchored V4 or single-source SoftLeg V3)")
    parser.add_argument("--practice", action="store_true", help="Reuse in-flight training states")
    parser.add_argument("--top-return-frac", type=float, default=0.,
                        help="Training-only top-platform return spawn fraction on stair lanes")
    parser.add_argument("--gate-interval", type=int, default=500)
    opt = parser.parse_args(args)
    if opt.dynamics_source is not None and opt.source is None:
        parser.error("--dynamics-source requires a V5 --source and cannot be used with --resume")
    if min(opt.max_iterations, opt.gate_interval) < 1 or opt.num_envs < 2:
        parser.error("Expected positive intervals and at least two environments")
    if not 0. <= opt.top_return_frac < 1.:
        parser.error("--top-return-frac must be in [0, 1)")
    opt.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(opt.seed)
    env = Environment(opt.num_envs, opt.device, opt.seed, practice=opt.practice, noisy=True,
                      training=True, top_return_frac=opt.top_return_frac)
    learner = None
    try:
        learner = Runner(env, opt.seed, source=opt.source, dynamics_source=opt.dynamics_source, resume=opt.resume)
        print(f"[TRANSFER] Source {learner.source}; actor updates {int(learner.learner.actor_updates)}; "
              f"actor frozen through {learner.learner.actor_frozen_until}", flush=True)
        if learner.iteration >= opt.max_iterations:
            raise ValueError("Training budget already exhausted")
        snapshot = dict(source=learner.source, options=vars(opt), config=env.cfg.to_dict(), algorithm=asdict(learner.config),
                        execution=asdict(learner.execution), spec=asdict(learner.spec))
        (opt.output/"task_config.json").write_text(json.dumps(snapshot, indent=2, default=str))
        learner.configure_logging(target_iteration=opt.max_iterations)
        elapsed = 0.
        with (opt.output/"metrics.jsonl").open("x") as stream:
            while learner.iteration < opt.max_iterations:
                start = time.perf_counter()
                i = learner.iteration
                span = min(10, opt.max_iterations-i, opt.gate_interval-i%opt.gate_interval, 250-i%250)
                previous = learner.real_steps
                metrics = learner.learn(span)[-1]
                elapsed += time.perf_counter()-start
                i = learner.iteration
                metrics.update(iteration=i, steps=learner.real_steps, train_seconds=elapsed, stage=env.curriculum.stage,
                               steps_per_iteration=opt.num_envs * learner.config.collect_steps,
                               collected_steps=learner.real_steps-previous, residual_mix=learner.actor.mix)
                if env.device.type == "cuda":
                    metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated(env.device) / 2**20
                if i % opt.gate_interval == 0:
                    result = check_stage(learner, opt.device)
                    env.curriculum.check(result["success"], result["episodes"],
                                         hardest_success=result["hardest_success"],
                                         hardest_episodes=result["hardest_episodes"], gait_ok=result["gait_ok"])
                    metrics.update(gate=result, next_stage=env.curriculum.stage)
                line = json.dumps(metrics, allow_nan=False)
                print(line, file=stream, flush=True)
                if i % 10 == 0 or i == opt.max_iterations:
                    print(line, flush=True)
                if i % 250 == 0 or i == opt.max_iterations:
                    learner.save(opt.output/f"model_{i}.pt")
    finally:
        if learner is not None:
            learner.close()
        env.close()
    return opt.output


def check_stage(learner, device):
    """原生环境构造器会重设随机种子，课程评估与采集隔离。"""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.device(device).type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            test = Environment(32 if learner.env.curriculum.stage == 0 else 40, device, 310000+learner.iteration)
            try:
                return gate(test, learner, learner.env.curriculum.stage)
            finally:
                test.close()
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
