# Copyright (c) 2026-2027 zh
"""平地步态筛选与迁移后的往返实测。示例
python tools/a2_screen_gait.py logs/screen.json model_223250.pt model_227250.pt --device cuda:0
python tools/a2_screen_gait.py logs/v5.json model_110000.pt --dynamics-source model_227250.pt --verify-migration --device cuda:0
"""

from copy import deepcopy
import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.a2_stairs.environment import Environment
from src.tasks.locomotion.a2_stairs.route import Failure, M, Phase
from src.tasks.locomotion.a2_stairs.terrain import COURSES, TARGET
from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import supporting_feet
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import FEET, FOOT_VELOCITY_XY, POSE
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor, predictor_weights

COMMANDS = (.20, .25, -.18, -.22)
SECONDS = 10


@torch.no_grad()
def measure(env, actor):
    task, ids = env.task, env.ids
    steps = round(SECONDS/task.dt)
    vx = env.state.physical.new_tensor(COMMANDS)[ids % len(COMMANDS)]
    route = task.route(env.state)
    route[:, M.PHASE] = torch.where(vx < 0, Phase.EXIT, Phase.APPROACH)
    route[:, M.FORWARD] = route[:, M.REVERSE] = vx.abs()
    env.state.command[:, 0] = vx
    env.history = task.observe(env.state)[:, None].repeat(1, 5, 1)
    start = env.state.physical[:, POSE][:, :2].clone()
    active = torch.ones_like(ids, dtype=torch.bool)
    peak = torch.zeros_like(vx)
    slip = torch.zeros_like(vx)
    supported = torch.zeros_like(vx)
    events = torch.zeros(env.n, 4, device=env.device)
    raised = torch.zeros_like(events, dtype=torch.bool)
    elapsed, reason = torch.zeros_like(ids), torch.zeros_like(ids)
    dx = torch.zeros_like(vx)
    first = actor(env.history)
    for tick in range(steps):
        action = first if not tick else actor(env.history)
        final, _, done = env.step(action)
        p = final.physical
        xy = p[:, POSE][:, :2] - start
        dx = torch.where(active, xy[:, 0], dx)
        peak = torch.maximum(peak, xy[:, 1].abs()*active)
        support = supporting_feet(p) & active[:, None]
        # 足底曾真正离地后才可记一次承重，不计接触信号的连续抖动。
        z = p[:, -1:] + p[:, FEET].reshape(-1, 4, 3)[:, :, 2] - .032
        events += raised & support
        raised = (raised | (z >= .015)) & ~support
        slip += (support * p[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2).norm(dim=-1)).sum(1)
        supported += support.sum(1)
        elapsed += active
        reason = torch.where(active, task.route(final)[:, M.FAIL].long(), reason)
        active &= ~done
        if not torch.allclose(env.state.command[active, 0], vx[active]):
            raise ValueError("Unexpected speed change in flat test")
    freq = events / (elapsed[:, None]*task.dt)
    average = dx / (elapsed*task.dt)
    slip /= supported.clamp_min(1)
    error = (average-vx).abs()
    passed = (active & (error <= .20*vx.abs()) & (peak <= .50)
              & (freq.amin(1) >= 1.) & (slip <= .10))
    results = []
    for k, speed in enumerate(COMMANDS):
        mask = ids % len(COMMANDS) == k
        results.append(dict(command=speed, passed=int(passed[mask].sum()), count=int(mask.sum()),
                            mean_vx=float(average[mask].mean()), mae=float(error[mask].mean()),
                            slip_mps=float(slip[mask].mean()), hz=freq[mask].mean(0).tolist(),
                            trials=dict(vx=average[mask].tolist(), slip=slip[mask].tolist(),
                                        peak=peak[mask].tolist(), hz=freq[mask].tolist(),
                                        failure=[Failure(i).name for i in reason[mask].tolist()],
                                        ticks=elapsed[mask].tolist(), passed=passed[mask].tolist())))
    rank = [min(g["passed"] for g in results), int(passed.sum()), -float((error + slip).mean())]
    return dict(results=results, rank=rank, first_action=first[0].tolist())


def verify(env, path, deployed, seed, dynamics_source=None):
    """先核对正向部署首拍，随后用迁移后的 EMA 走完各行首个回合。"""
    from src.tasks.locomotion.a2_stairs.evaluation import rollout
    from src.tasks.locomotion.a2_stairs.learning import Runner
    runner = Runner(env, seed, source=path, dynamics_source=dynamics_source)
    try:
        with torch.no_grad():
            policy = runner.agent
            torch.manual_seed(seed)
            env.reset()
            first = deployed(env.history)
            error = (policy(env.history) - first).abs().max()
            if float(error) != 0.:
                raise ValueError("First action mismatch after migration")
            torch.manual_seed(seed)
            flat = env.flights == COURSES[0]
            course = torch.tensor([0], device=env.device) if flat else None
            result = rollout(env, policy, torch.zeros_like(env.ids), course=course, diagnostics=True)
            result["first_action_error"] = float(error)
            result["source"] = runner.source
            return result
    finally:
        runner.close()


def screen(args, *, dynamics_source=None, stairs_speed=None):
    if (dynamics_source is not None or stairs_speed is not None) and not args.verify_migration:
        raise ValueError("Dual-source and stair probes require --verify-migration")
    speeds = None if args.verify_migration else (.2, .18)
    flights, n = COURSES[0], 4 * args.lanes
    if stairs_speed is not None:
        flights, n, speeds = (TARGET,), args.lanes, (stairs_speed, .18)
    env = Environment(n, args.device, args.seed, flights=flights, speeds=speeds)
    try:
        report = dict(seed=args.seed, device=args.device, seconds=None if args.verify_migration else SECONDS,
                      steps=flights[0].count, speeds=speeds if args.verify_migration else COMMANDS,
                      domain_randomization=env.cfg.domain_randomization.enabled, noisy=env.noisy, candidates=[])
        torch.manual_seed(args.seed)
        env.reset()
        snapshot = deepcopy(env.snapshot())
        for path in args.checkpoint:
            data = torch.load(path, map_location="cpu", weights_only=True)
            if not args.verify_migration and not (data.get("a2_v6") and data.get("tgi") and data.get("a2_v5_full")):
                raise ValueError("Expected V6 TGI checkpoint")
            actor, _ = checkpoint_actor(data)
            env.task.foothold_predictor.load_state_dict(predictor_weights(data))
            env.resume(snapshot)
            actor = actor.to(args.device)
            result = (verify(env, path, actor, args.seed, dynamics_source) if args.verify_migration else measure(env, actor))
            result.update(path=str(path), iteration=data["iteration"])
            report["candidates"].append(result)
            print("Screen", path, result.get("rank", result.get("success")), flush=True)
        return report
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path, nargs="+")
    parser.add_argument("--device", required=True)
    parser.add_argument("--verify-migration", action="store_true")
    parser.add_argument("--dynamics-source", type=Path, help="V6 TGI dynamics checkpoint for a V5 policy")
    parser.add_argument("--stairs-speed", type=float, choices=(.20, .25, .50),
                        help="Test the 40-step route at this forward speed and reverse at 0.18 m/s")
    parser.add_argument("--seed", type=int, default=463921)
    parser.add_argument("--lanes", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.lanes < 1:
        parser.error("Expected new report path and positive lane count")
    report = screen(args, dynamics_source=args.dynamics_source, stairs_speed=args.stairs_speed)
    with args.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
