# Copyright (c) 2026-2027 zh
"""在 2 ms 原始物理环境中校准整条 MPC 轨迹的 50 Hz 位置动作，不重置执行端。

示例（使用 MPC Python 环境）：
python -B -m tools.a2_tracker_data_pd --mpc ../../A2-mpc/mpc-wbc \
    --source logs/tracker/routes/flat00 --out logs/tracker/pd/flat00
"""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from src.tasks.locomotion.a2_visual.tracker_pd import (
    DEFAULT, DT, SCALE, SUBSTEPS, Servo, check, goal_at, targets,
)
from tools.a2_visual_experts import scene
from src.tasks.locomotion.a2_visual.tracker_candidates import choose


def calibrate(raw, servo, *, actions=None, geometry=None, choices=None):
    """自然静止起步，候选在副本上比较，真实状态与电机整个回合连续推进。"""
    seed = targets(raw)
    n = len(seed)
    state = mujoco.MjData(servo.model)
    state.qpos[:], state.qvel[:] = raw["qpos"][0], raw["qvel"][0]
    if np.any(state.qvel) or not np.isfinite(seed).all():
        raise ValueError("Expected a stationary start and finite commands")
    mujoco.mj_forward(servo.model, state)
    queue = np.zeros((3, 12))
    records = []
    for i in range(n):
        if actions is None:
            end = min(i+2, n)
            targets_at_end = [goal_at(raw, t) for t in range(i+1, end+1)]
            post = raw["load"][1+i*SUBSTEPS:1+end*SUBSTEPS]
            support = post.reshape(-1, SUBSTEPS, 4) >= 6.
            choice = choose(servo, state, queue, seed[i:end], targets_at_end, support, geometry)
            if choice is None:
                raise RuntimeError(f"No robust PD solution at {i}/{n}")
            action = choice.action
            if choices is not None:
                choices.append((choice.tested, choice.feasible, choice.score))
        else:
            action = actions[i]
        row = (state.qpos.copy(), state.qvel.copy(), queue.flatten(), state.qacc_warmstart.copy(), action)
        queue, load, edge, leg, sat = servo.apply(state, queue, DEFAULT+SCALE*action, measure=True)
        foot = state.geom_xpos[servo.ids]
        valid, root, joint, endpoint = check(state, foot, goal_at(raw, i+1), edge, leg, sat)
        records.append((*row, load, edge, leg, sat, valid, root, joint, endpoint,
                        state.qpos.copy(), state.qvel.copy(), foot))
        if not np.isfinite(state.qpos).all() or root > .1:
            raise RuntimeError(f"Trajectory diverged at {i}/{n}")
    fields = ("qpos", "qvel", "motor", "warmstart", "action", "load", "edge", "leg", "saturation",
              "valid", "position_error", "joint_error", "foot_error", "next_qpos", "next_qvel", "next_feet")
    return dict(zip(fields, map(np.asarray, zip(*records)), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.mpc.resolve()))
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((args.source/"config.json").read_text())
    phases = dict(json.loads((args.source/"events.json").read_text()))
    with np.load(args.source/"raw.npz", allow_pickle=False) as archive:
        raw = dict(archive)
    if (cfg["dt"] != DT or cfg["delay_ms"] != 4 or cfg["motor_tau_ms"] != 5
            or phases["finished"] != len(raw["time"]) or raw["leg"].max() >= 5.):
        raise ValueError("Incompatible or incomplete expert")
    servo = Servo(scene(cfg["rise"], cfg["run"], cfg["steps"])[0])
    choices = []
    geometry = cfg["rise"], cfg["run"], cfg["steps"]
    data = calibrate(raw, servo, geometry=geometry, choices=choices)
    repeated = calibrate(raw, servo, actions=data["action"])
    if any(not np.array_equal(data[k], repeated[k]) for k in data):
        raise RuntimeError("Frozen action replay changed")
    n = len(data["valid"])
    post = np.arange(1, SUBSTEPS*n+1).reshape(n, SUBSTEPS)
    matching = ((data["load"] >= 6.) == (raw["load"][post] >= 6.)).mean()
    maxima = {k: float(data[k].max()) for k in ("position_error", "joint_error", "foot_error", "leg", "edge")}
    stats = dict(source=str(args.source.resolve()), valid=int(data["valid"].sum()), frames=n, **maxima,
                 saturation=int(data["saturation"].sum()), exact_replay=True, support_match=float(matching),
                 candidates=int(sum(v[0] for v in choices)), feasible=int(sum(v[1] for v in choices)),
                 perturbation=dict(linear_y=.003, angular_z=-.006),
                 end_speed=float(np.linalg.norm(data["next_qvel"][-25:, :3], axis=-1).max()),
                 x_max=float(data["next_qpos"][:, 0].max()), x_end=float(data["next_qpos"][-1, 0]),
                 action_limit=float(np.abs(data["action"]).max()), mujoco=mujoco.__version__)
    (args.out/"report.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(json.dumps(stats), flush=True)
    np.savez_compressed(args.out/"pd.npz", **data, choices=np.asarray(choices))


if __name__ == "__main__":
    main()
