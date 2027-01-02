# Copyright (c) 2026-2027 zh
"""用独立起步距离生成同规格楼梯的单向与连续往返轨迹。

在 MPC 环境运行示例：
python -B -m tools.a2_tracker_data_stairs --mpc ../../A2-mpc/mpc-wbc --out logs/tracker/routes \
    --course 1 --level 0 --steps 2 --offset .03
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np

from tools.a2_visual_experts import DT, Expert


def capture(args):
    sys.path.insert(0, str(args.mpc.resolve()))
    from a2_stairs.model import initialize
    from a2_stairs.descent import ContinuousDown

    source = args.out
    source.mkdir(exist_ok=False, parents=True)
    revision = subprocess.check_output(["git", "-C", str(args.mpc), "rev-parse", "HEAD"], text=True).strip()
    config = dict(course=args.course, level=args.level, rise=args.rise, run=args.run, steps=args.steps,
                  dt=DT, revision=revision, mujoco=mujoco.__version__, delay_ms=4, motor_tau_ms=5,
                  offset=args.offset, speed=args.speed, period=args.period, phase=args.phase,
                  mpc=str(args.mpc.resolve()))
    (source/"config.json").write_text(json.dumps(config, indent=2))
    expert = Expert(args.rise, args.run, args.steps, args.course)
    # 同时平移四只脚和机身，重新执行原始 IK；整个回合仍从静止状态开始。
    delta = args.offset if args.course == 2 else -args.offset
    expert.base[0] += delta
    expert.feet[:, 0] += delta
    initialize(expert.model, expert.plant, expert.base, np.eye(3), expert.feet)
    if args.course in (1, 3):
        expert.ascend(args.speed, args.course == 1)
    if args.course == 3:
        expert.walk(expert.edge+3.42, expert.height, "platform")
        expert.walk(expert.edge+.44+args.offset, expert.height, "return")
    if args.course in (2, 3):
        # 每条规划独立运行，切换时序只影响当前进程中的这次规划。
        default = ContinuousDown.period, ContinuousDown.offset
        ContinuousDown.period, ContinuousDown.offset = args.period, args.phase
        try:
            expert.descend()
        finally:
            ContinuousDown.period, ContinuousDown.offset = default
        expert.walk(-3.40, 0., "exit")
    expert._mark("finished")
    keys = ("qpos", "qvel", "feet", "load", "force", "edge", "leg", "command",
            "torque", "time", "sent", "stance", "planned_feet")
    data = dict(zip(keys, map(np.asarray, zip(*expert.log)), strict=True))
    if data["leg"].max() >= 5.:
        raise ValueError("Unexpected leg collision")
    np.savez_compressed(source/"raw.npz", **data)
    (source/"events.json").write_text(json.dumps(expert.events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--course", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--rise", type=float, default=.10)
    parser.add_argument("--run", type=float, default=.30)
    parser.add_argument("--offset", type=float, required=True)
    parser.add_argument("--speed", type=float, default=.25)
    parser.add_argument("--period", type=int, choices=(450, 500, 550), default=500)
    parser.add_argument("--phase", type=int, choices=range(70, 96), default=80)
    capture(parser.parse_args())
