# Copyright (c) 2026-2027 zh
"""内容：固定初态、指令和地形，用真实物理评价 A2 的首次回合。
用法：
    python scripts/evaluate_a2.py <model.pt> --device cuda:0 --num-envs 64
    python scripts/evaluate_a2.py <model.pt> --seed 12017 --v5-descent-output down40.json
"""

import argparse
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.mdp.a2_course_terrain import stair_layouts
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import VELOCITY_HEADING
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback


@torch.no_grad()
def evaluate(env, policy, family, level, *, seed, branch, seconds):
    adapter = env.adapter
    device = adapter.device
    adapter.terrain_curriculum.set_flat_specialist(False)
    adapter.terrain_curriculum.set_route(family, level)
    speed = -.3 if adapter.terrain_curriculum.v6 and family == 3 else .5
    adapter.set_play_commands((speed, 0., 0.))
    torch.manual_seed(seed)
    obs = env.reset()
    initial = adapter.task.world_position(adapter.get_state())
    course = adapter.terrain_curriculum
    size = adapter.num_envs
    alive = torch.ones(size, dtype=torch.bool, device=device)
    passed = torch.zeros_like(alive)
    failed = torch.zeros_like(alive)
    count = torch.zeros(size, device=device)
    progress = torch.zeros_like(count)
    speed_error = torch.zeros_like(count)
    max_progress = torch.zeros_like(count)
    stalled = torch.zeros_like(alive)
    strict = torch.zeros_like(alive)
    rear_first = torch.zeros_like(alive)
    landing = torch.zeros_like(alive)
    reasons = torch.zeros(3, device=device, dtype=torch.long)
    speed_peak = torch.zeros_like(count)
    descent_peak = torch.zeros_like(count)
    track_feet = family == 3 and course.map.cfg.course_v5 and not course.v6
    if track_feet:
        latch = adapter.task.support_latch(adapter.get_state())
        landings = torch.zeros(4, device=device, dtype=torch.long)
    for _ in range(math.ceil(seconds / adapter.step_dt)):
        action = policy(obs) if branch == "actor" else torch.zeros((size, 12), device=device)
        obs, _, terminated, truncated, info = env.step(action)
        state = info["final_state"]
        if track_feet:
            # 保留首次回合终态，重置后不再计入步频或峰速。
            current = adapter.task.support_latch(state)
            landings += (current & ~latch & alive[:, None]).sum(0)
            latch = current
        progress = torch.where(alive, adapter.task.world_position(state)[:, 0] - initial[:, 0], progress)
        max_progress = torch.maximum(max_progress, progress)
        if course.v2:
            stalled |= alive & course.last_stalled
            strict |= alive & course.last_strict_success
            rear_first |= alive & course.last_rear_first
            landing |= alive & course.last_landing_seen
            reasons += (course.failure_reasons & (alive & terminated)).sum(-1)
        vx = adapter.task.tracking_velocity(state)[:, 0]
        speed_error += alive * (vx - speed).square()
        if course.v6:
            yaw = adapter.task.yaw(state)
            v = state.physical[:, VELOCITY_HEADING]
            vx = (yaw.cos() * v[:, 0] - yaw.sin() * v[:, 1]).abs()
        speed_peak = torch.maximum(speed_peak, vx * alive)
        descent_peak = torch.maximum(descent_peak, -state.physical[:, VELOCITY_HEADING.stop - 1] * alive)
        count += alive
        passed |= alive & adapter.last_course_success
        failed |= alive & terminated
        alive &= ~(terminated | truncated)
        if not alive.any():
            break
    report = {
        "episodes": size, "succeeded": int(passed.sum()), "fell": int(failed.sum()),
        "unfinished": size - int((passed | failed).sum()), "success_rate": float(passed.float().mean()),
        "forward_rmse_mps": float((speed_error.sum() / count.sum()).sqrt()),
        "mean_progress_m": float(progress.mean()), "mean_duration_s": float(count.mean()) * adapter.step_dt,
    }
    report["mean_max_progress_m"] = float(max_progress.mean())
    if course.v2:
        report.update(stalled=int(stalled.sum()), tilt_failures=int(reasons[0]),
                      clearance_failures=int(reasons[1]), lane_failures=int(reasons[2]))
        if family >= 2:
            report.update(strict_success=int(strict.sum()), rear_first=int(rear_first.sum()))
            continuous = course.map.cfg.course_v4 and len(stair_layouts(course.map.cfg)[level]) == 1
            report["reached_midpoint" if continuous else "reached_landing"] = int(landing.sum())
            # 单列逐级承重且未出现明显超速的样本，防止滑落后恢复被误读为受控通过。
            if family == 3:
                controlled = strict & (speed_peak <= 1.) & (descent_peak <= 1.)
                report["strict_without_overspeed"] = int(controlled.sum())
    report.update(mean_peak_vx_mps=float(speed_peak.mean()), mean_peak_descent_mps=float(descent_peak.mean()))
    if track_feet:
        # 按有效环境秒汇总每足的锁存上升沿，顺序为 FL、FR、RL、RR。
        hz = (landings / (count.sum() * adapter.step_dt)).tolist()
        report.update(foot_frequency_hz=hz, min_hz=min(hz), max_hz=max(hz),
                      peak_drop_over_1mps_rate=float((descent_peak > 1.).float().mean()))
    return report


def evaluation_cases(course):
    cases = [("flat", 0, 0), ("rough", 1, course.max_level)]
    directions = (("up_", 2), ("down_", 3)) if course.two_flights else (("", 2),)
    layouts = stair_layouts(course.map.cfg)
    for direction, family in directions:
        for level, rise in enumerate(course.heights):
            name = f"open_stairs_{direction}{rise:.2f}m"
            if course.map.cfg.course_v4:
                name += "_" + "+".join(map(str, layouts[level]))
            cases.append((name, family, level))
    return cases


def main():
    parser = argparse.ArgumentParser(description="Evaluate the A2 course in MuJoCo.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--branch", choices=["actor", "zero"], default="actor")
    parser.add_argument("--v5-descent-output", type=Path,
                        help="Only evaluate the V5 20 cm continuous 40-step descent and write its JSON report")
    args = parser.parse_args()
    if args.num_envs < 1 or (args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0)):
        parser.error("num-envs and seconds must be positive")
    output = args.v5_descent_output
    env, policy = make_playback("Unitree-A2-SuperMimic-Course", checkpoint_file=args.checkpoint,
                                num_envs=args.num_envs, device=args.device,
                                evaluation_seed=args.seed if output is not None else None)
    try:
        course = env.adapter.terrain_curriculum
        seconds = args.seconds
        if seconds is None:
            seconds = env.adapter.cfg.env.episode_length_s if course.map.cfg.course_v4 else 12.
        if output is not None:
            if not course.map.cfg.course_v5 or course.v6:
                parser.error("--v5-descent-output requires a V5 checkpoint")
            level = course.layouts.index((40,))
            report = evaluate(env, policy, 3, level, seed=args.seed, branch=args.branch, seconds=seconds)
            report.update(seed=args.seed, branch=args.branch, seconds=seconds, checkpoint=str(args.checkpoint),
                          rise_m=course.heights[level], steps=40, command_mps=.5)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            return
        report = {name: evaluate(env, policy, family, level, seed=args.seed, branch=args.branch,
                                 seconds=seconds) for name, family, level in evaluation_cases(course)}
        print(json.dumps({"seed": args.seed, "branch": args.branch, "seconds": seconds, "checkpoint": str(args.checkpoint),
                          "results": report}, indent=2, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
