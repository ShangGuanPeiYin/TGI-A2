# Copyright (c) 2026-2027 zh
"""把 MPC 真实状态与受力量逐拍送入训练状态机，复核自然起步、换向、超时与终态。

示例（项目 Python 环境）：
OMP_NUM_THREADS=1 python -B -m tools.a2_visual_route_check \
    --input logs/a2_visual_experts/20261229_1531_verified --out logs/a2_visual_verify/20261229_1542
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.tasks.locomotion.a2_stairs.route import Failure, M, Phase
from src.tasks.locomotion.a2_visual.environment import Environment
from src.tasks.locomotion.a2_visual.expert import ExpertBank
from src.tasks.locomotion.go2_supermimic.mdp.reference_rotations import mv3, quat_to_mat
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN


def trajectory(task, folder, bank, clip, origin):
    """用训练中的同一套运动学生成足速和身体姿态。路线使用实际触地力，忽略无关的力矩和加速度。"""
    n = int(bank.lengths[clip])
    pose = bank.qpos[clip, :n]
    vel = bank.qvel[clip, :n]
    rot = quat_to_mat(pose[:, 3:7])
    generalized = (pose[:, :3]+origin, rot, vel[:, :3], mv3(rot, vel[:, 3:6]), pose[:, 7:], vel[:, 6:])
    with np.load(folder / "raw.npz", allow_pickle=False) as src:
        f = torch.from_numpy(src["force"][:10*n:10]).float()
        leg = torch.from_numpy(src["leg"][:10*n]).reshape(n, 10, 4).amax((1, 2))
    aux = pose.new_zeros(n, 44)
    aux[:, 12:16] = f.norm(dim=2) > 0
    aux[:, 16:28] = -f.flatten(1)
    aux[:, 40] = leg
    return task.physical_state(generalized, aux)


@torch.no_grad()
def replay(env, directory):
    task = env.task
    bank = task.bank
    # 同一条平地示范覆盖单向起停和完整双向两课。
    paths = sorted((directory / "bank").glob("*.npz"))
    pairs = [(c, k) for c in range(4) for k in range(2 if c == 0 else 12)]
    course, level = torch.tensor(pairs).T
    clips = bank.select(course, level)
    rows = env.terrain_rows[clips]
    origins = env.origins[rows]
    layout = task.surface.layouts[rows]
    series = [trajectory(task, directory/paths[i].stem, bank, i, origin) for i, origin in zip(clips, origins)]
    data = torch.nn.utils.rnn.pad_sequence(series)
    context = data.new_zeros(len(clips), task.spec.context_dim)
    context[:, CONTEXT_ORIGIN] = origins
    context[:, CONTEXT_ORIGIN.start] += (layout[:, 0]-1).relu()*layout[:, 2]/2
    state = task.start(data[0], context, layout, torch.zeros_like(course), course, level, clips)
    results = {}
    active = torch.ones_like(course, dtype=torch.bool)
    start_exit = torch.full_like(course, -1)
    first_move = start_exit.clone()
    most_idle = torch.zeros_like(course)
    for t in range(1, len(data)):
        nxt = state.detached_clone()
        nxt.physical.copy_(data[t])
        task._route_step(state, nxt)
        m = task.route(nxt)
        exit_phase = (m[:, M.PHASE] == Phase.EXIT) & active
        start_exit.masked_fill_(exit_phase & (start_exit < 0), t)
        first_move.masked_fill_(exit_phase & (first_move < 0) & (m[:, M.ANCHOR] >= .08), t)
        most_idle = torch.maximum(most_idle, m[:, M.IDLE].long())
        done = active & (task.terminal(nxt) | (bank.lengths[clips] == t+1))
        for i in done.nonzero().flatten().tolist():
            phase, fail = Phase(int(m[i, M.PHASE])), Failure(int(m[i, M.FAIL]))
            results[f"course{course[i]}_L{level[i]:02}"] = dict(
                success=phase == Phase.SUCCESS and fail == Failure.NONE, phase=phase.name, failure=fail.name,
                up=int(m[i, M.UP]), down=int(m[i, M.DOWN]), end_tick=t, max_idle_ticks=int(most_idle[i]),
                exit_tick=int(start_exit[i]), first_8cm_tick=int(first_move[i]))
        active &= ~done
        if not active.any():
            break
        state = nxt
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    bank = ExpertBank.load(args.input/"bank", "cpu")
    env = Environment(8, "cpu", 623002, bank=bank, training=False)
    try:
        results = replay(env, args.input)
    finally:
        env.close()
    (args.out/"route.json").write_text(json.dumps(results, indent=2, sort_keys=True))
    if not all(row["success"] for row in results.values()):
        raise RuntimeError("Expert route failures found")
    print("PASS", len(results))
