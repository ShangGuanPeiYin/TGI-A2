# Copyright (c) 2026-2027 zh
"""冻结旧版上楼策略，正交改变踏深和高度。用法 python tools/a2_stair_matrix.py model_227250.pt matrix.json"""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.supermimic.interfaces import append_history
from src.tasks.locomotion.a2_stairs.environment import Environment
from src.tasks.locomotion.a2_stairs.terrain import Flight
from src.tasks.locomotion.a2_stairs.route import M, Failure
from src.tasks.locomotion.go2_supermimic.mdp import a2_perception as lidar
from src.tasks.locomotion.go2_supermimic.mdp.gait_rewards import gait_phase
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor, predictor_weights


def historical_frame(task, state, cfg, oracle):
    # 旧策略额外接收步态相位和相对出生中线的航向/偏移。仅逐帧比较上行入口。
    frame = task.observe(state)
    if oracle:
        pos, yaw = task.world_position(state), task.yaw(state)
        centers = frame[:, 45:53].reshape(-1, 4, 2)
        samples = centers[:, :, None] + task.patch_offsets * lidar.RESOLUTION
        xy = pos[:, None, None, :2] + lidar.yaw_transform(samples, yaw[:, None, None])
        height = task.surface_height(xy) - pos[:, None, None, 2]
        frame[oracle, 53:153] = height.flatten(1)[oracle].clamp(-1.5, 1.5)
        frame[oracle, 153:253] = 1.
        frame[oracle, 253] = 0.
    phase = 2*torch.pi*gait_phase(state, task.dt, cfg.reward.gait.period)
    yaw = task.yaw(state)
    extra = torch.stack((phase.sin(), phase.cos(), -yaw.sin(), yaw.cos(), state.physical[:, 71]), 1)
    return torch.cat((frame[:, :45], extra, frame[:, 45:]), 1)


@torch.no_grad()
def run(checkpoint):
    source = load_playback_source(checkpoint)
    actor, _ = checkpoint_actor(source.checkpoint)
    flights = tuple(Flight(6, h, t) for h, t in product((.14,.16,.17,.18,.19,.20), (.30,.275,.25,.225,.20)))
    # 最后两行重复目标几何，只改变感知或移除残差。
    n = len(flights)+2
    env = Environment(n, "cpu", 101, flights=flights, speeds=(.25,.2), controlled=True, eth=False)
    try:
        task = env.task
        task.foothold_predictor.load_state_dict(predictor_weights(source.checkpoint))
        rows = env.ids.clamp_max(len(flights)-1)
        env.reset(rows=rows)
        get_frame = lambda: historical_frame(task, env.state, source.cfg, [n-2])
        history = get_frame()[:, None].repeat(1, 5, 1)
        active = torch.ones(n, dtype=torch.bool)
        result = [None]*n
        for tick in range(1, 751):
            action = actor(history)
            action[-1] = actor.corrected_base(history[-1:])[0]
            final, _, done = env.step(action)
            m = task.route(final)
            finished = active & (done | (m[:, M.UP] >= 2) | (tick == 750))
            for i in finished.nonzero().flatten().tolist():
                flight = flights[rows[i]]
                result[i] = dict(rise=flight.rise, tread=flight.tread, seconds=tick*task.dt,
                                 variant="oracle" if i==n-2 else "base" if i==n-1 else "lidar",
                                 steps=int(m[i, M.UP]), failure=Failure(int(m[i, M.FAIL])).name)
            active &= ~finished
            if not active.any():
                break
            history = append_history(history, get_frame())
        return dict(checkpoint=str(checkpoint), seed=101, speed=.25, limit_s=15, results=result)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    report = run(args.checkpoint)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
