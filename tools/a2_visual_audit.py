# Copyright (c) 2026-2027 zh
"""从 50 Hz 状态逐条核对几何、四足触地顺序、停稳时长与实际行程。

示例（项目 Python 环境）：
python -B -m tools.a2_visual_audit --input logs/a2_visual_experts/20261229_1531_verified \
    --out logs/a2_visual_verify/20261229_1540
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.tasks.locomotion.a2_visual.course import DOWN, FLAT, ROUND, UP
from src.tasks.locomotion.a2_visual.expert import _read


def stop(x, valid, start, end, direction, distance):
    """查找同一停车区内连续静止的最长时间，起点为实际越界时对应的机身位置。"""
    delta = (x[start:end] - x[start]) * direction
    mask = valid[start:end] & (delta >= distance) & (delta <= distance+.25)
    change = np.diff(np.r_[0, mask, 0])
    begin = np.flatnonzero(change == 1)
    duration = np.flatnonzero(change == -1) - begin
    if not len(duration) or duration.max() < 25:
        raise ValueError(f"No stable stop after {distance} m at frame {start}")
    i = duration.argmax()
    j = int(begin[i] + duration[i] - 1)
    return dict(cross_frame=start, cross_x_m=float(x[start]), stop_frame=start+j,
                stop_x_m=float(x[start+j]), travel_m=float(delta[j]),
                held_s=float(.02*duration[i]), max_travel_m=float(delta.max()))


def flight(level, loaded, steps, descend):
    """各级分别记录每只脚的首次有效承重。要求上行前足先着地，返回后足先着地。"""
    order = range(steps-1, -1, -1) if descend else range(1, steps+1)
    frames = np.arange(len(loaded))[:, None]
    t = np.stack([np.where((level == i) & loaded, frames, len(level)).min(0) for i in order])
    front, rear = t[:, :2].min(1), t[:, 2:].min(1)
    if (t == len(level)).any() or (np.diff(t, axis=0) <= 0).any():
        raise ValueError("Missing or misordered foot support on staircase")
    if not np.all(rear < front if descend else front < rear):
        raise ValueError("Unexpected leading feet")
    return dict(step_ids=list(order), first_load_frame=t.tolist())


def inspect(path):
    d = _read(path)
    c, steps = int(d["course"]), int(d["geometry"][2])
    directory = path.parent.parent / path.stem
    cfg = json.loads((directory / "config.json").read_text())
    events = dict(json.loads((directory / "events.json").read_text()))
    if (events.get("finished", 0)//10 != len(d["time"]) or cfg["dt"] != .002
            or cfg["level"] != int(d["level"]) or cfg["course"] != c
            or not np.array_equal([cfg["rise"], cfg["run"], cfg["steps"]], d["geometry"])):
        raise ValueError(f"Source metadata mismatch in {path}")
    with np.load(path, allow_pickle=False) as src:
        leg = float(src["leg_peak"].max())
        edge = float(src["edge_peak"].max())
    h, r, _ = d["geometry"]
    q, v = d["qpos"], d["qvel"]
    x, foot, load = q[:, 0], d["feet"], d["contact"]
    w, a, b, z = q[:, 3:7].T
    yaw = np.arctan2(2*(w*z+a*b), 1-2*(b*b+z*z))
    if leg > 5 or np.max(abs(yaw)) >= np.pi/6:
        raise ValueError(f"Heading or collision failure in {path}")
    top = (steps-1)*r
    if steps:
        level = np.clip(np.floor(foot[..., 0]/r)+1, 0, steps)
        load = load & (abs(foot[..., 2]-.032-level*h) <= .03) & (abs(foot[..., 1]) <= .4)
    support = load.sum(1)
    stable = ((support >= 3) & (np.linalg.norm(v[:, :2], axis=1) < .05)
              & (np.linalg.norm(v[:, 3:6], axis=1) < .15) & (abs(yaw) < np.pi/12))
    sign = d["command"][:, 0]
    index = np.arange(len(x))
    turn = int(np.flatnonzero(sign < 0.)[0]) if c in (ROUND, FLAT) else 0 if c == DOWN else len(x)
    if np.any(sign[turn:] > 0):
        raise ValueError(f"Unexpected reversal in {path}")
    report = dict(config=cfg, events_500hz=events, frames_50hz=len(x), first_riser_x_m=0.,
                  last_riser_x_m=float(top), landing_start_x_m=float(steps*r),
                  start_x_m=float(x[0]), final_x_m=float(x[-1]), yaw_max_deg=float(np.rad2deg(abs(yaw)).max()),
                  leg_max_n=leg, edge_max_n=edge, cmd_range_mps=[float(sign.min()), float(sign.max())],
                  vx_range_mps=[float(v[:, 0].min()), float(v[:, 0].max())])
    for name, start, end in zip(events, list(events.values()), list(events.values())[1:]):
        s = slice((start+9)//10, (end+9)//10)
        report[name] = dict(mean_vx_mps=float(v[s, 0].mean()), mean_cmd_mps=float(sign[s].mean()))
    if c in (ROUND, UP):
        report["ascent"] = flight(level, load & (index < turn)[:, None], steps, False)
        t = int(np.flatnonzero((support >= 2) & (foot[..., 0] >= top+.032).all(1))[0])
        report["top_stop"] = stop(x, stable, t, turn, 1, 3. if c == ROUND else .2)
    if c in (ROUND, DOWN):
        report["descent"] = flight(level, load & (index >= turn)[:, None], steps, True)
        t = int(np.flatnonzero((support >= 2) & (foot[..., 0] < -.032).all(1) & (index >= turn))[0])
        report["bottom_stop"] = stop(x, stable, t, len(x), -1, 3.)
    if c == FLAT:
        report["forward_stop"] = stop(x, stable, 0, turn, 1, 1.)
        report["reverse_stop"] = stop(x, stable, report["forward_stop"]["stop_frame"], len(x), -1, 1.1)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    summaries = {}
    for path in sorted((args.input / "bank").glob("*.npz")):
        print("Checking", path, flush=True)
        summaries[path.stem] = inspect(path)
    if not summaries:
        raise ValueError("No exported trajectories")
    (args.out / "audit.json").write_text(json.dumps(summaries, indent=2, allow_nan=False))
    print("PASS", len(summaries))
