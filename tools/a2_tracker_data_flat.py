# Copyright (c) 2026-2027 zh
"""使用上游 MPC 与 WBC 无重置采集前行、停稳、倒走和停车的完整线路。

在 MPC 环境运行示例：
python -B -m tools.a2_tracker_data_flat --mpc ../../A2-mpc/mpc-wbc --out logs/tracker/routes --route 0
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np

from tools.a2_visual_experts import DT, Expert


# 每条路线分别配置正负速度的绝对值、半步数量及停车额外半步。每次发令由上游插值。
ROUTES = (
    (.160, 22, .185, 21, 0), (.170, 23, .200, 21, 1), (.180, 20, .225, 17, 2),
    (.190, 21, .165, 24, 1), (.200, 18, .240, 17, 0), (.210, 19, .180, 23, 2),
    (.220, 17, .215, 18, 1), (.230, 16, .195, 21, 0), (.240, 17, .230, 18, 2),
    (.250, 15, .210, 19, 1), (.185, 21, .205, 19, 2), (.225, 18, .220, 20, 0),
    (.205, 19, .235, 17, 1), (.235, 17, .175, 23, 1),
)


def walk(expert, name, speed, count, extend):
    from a2_stairs.auto_down import LevelMove
    from a2_stairs.flat import STEP
    from a2_stairs.mpc import ForceMPC

    expert._mark(name)
    expert.wbc.joint_speeds = None
    commands = np.zeros((count+extend, 2))
    commands[:count, 0] = speed
    plan = LevelMove(expert.base[:2], 0., 0., commands, initial_feet=expert.feet, initial_z=expert.base[2])
    mpc = ForceMPC(expert.robot)
    goal = expert.base[0]+speed*STEP*count
    for k in range(plan.duration):
        expert._read()
        ref = plan.reference(k*DT, mpc)
        expert._act(ref, mpc, ref.base_vel[0])
    expert.base, expert.feet = ref.base_pos.copy(), plan.feet[-1].copy()
    expert._settled(goal)


def capture(args):
    sys.path.insert(0, str(args.mpc.resolve()))
    path = args.out/f"flat{args.route:02}"
    path.mkdir(exist_ok=False, parents=True)
    revision = subprocess.check_output(["git", "-C", str(args.mpc), "rev-parse", "HEAD"], text=True).strip()
    fwd, n, back, k, extend = ROUTES[args.route]
    config = dict(course=0, level=0, rise=0., run=0., steps=0, dt=DT, revision=revision,
                  mujoco=mujoco.__version__, delay_ms=4, motor_tau_ms=5,
                  plan=ROUTES[args.route], mpc=str(args.mpc.resolve()))
    (path/"config.json").write_text(json.dumps(config, indent=2))
    expert = Expert(0., 0., 0, 0)
    walk(expert, "forward", fwd, n, extend)
    walk(expert, "backward", -back, k, 0)
    expert._mark("finished")
    keys = ("qpos", "qvel", "feet", "load", "force", "edge", "leg", "command",
            "torque", "time", "sent", "stance", "planned_feet")
    data = dict(zip(keys, map(np.asarray, zip(*expert.log)), strict=True))
    if data["leg"].max() >= 5. or data["edge"].max() >= 5.:
        raise ValueError("Unexpected collision during nominal flat motion")
    np.savez_compressed(path/"raw.npz", **data)
    (path/"events.json").write_text(json.dumps(expert.events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--route", type=int, choices=range(len(ROUTES)), required=True)
    capture(parser.parse_args())
