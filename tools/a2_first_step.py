# Copyright (c) 2026-2027 zh
"""冻结旧 TGI，在原入口复查首级换步。用法 python tools/a2_first_step.py model_227250.pt report.json"""

import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import supporting_feet
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import JOINT_TORQUE, JOINT_OFFSET
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_model import A2ImpulseModel
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback


@torch.no_grad()
def inspect(env, policy, checkpoint):
    adapter = env.adapter
    task = adapter.task
    course = adapter.terrain_curriculum
    course.set_flat_specialist(False)
    course.set_route(2, 13)
    adapter.set_play_commands((.25, 0., 0.))
    model = A2ImpulseModel(task, adapter.cfg.algo.wm_hidden)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["world_model"])
    torch.manual_seed(101)
    obs = env.reset()
    start = task.world_position(adapter.get_state())
    trace = []
    for tick in range(1, 501):
        before = adapter.get_state()
        action = policy(obs)
        actor = task.v2_actor
        base = actor.corrected_base(obs["history"])
        residual = (action-base)/(actor.residual_limit*actor.residual_fraction(obs["history"])).clamp_min(1e-5)
        predicted, _, _ = model.transition(before, action)
        obs, _, term, trunc, info = env.step(action)
        state = info["final_state"]
        p = state.physical
        pos = task.world_position(state)
        joints = p[:, JOINT_OFFSET] + task.default_joint_pos
        limits = task.joint_limits
        trace.append(dict(t=tick*task.dt, dx=float((pos-start)[0, 0]), vx=float(p[0, 4]),
            support=supporting_feet(p)[0].tolist(), q=joints[0].tolist(),
            min_soft_margin=float(torch.minimum(joints-limits[:, 0], limits[:, 1]-joints).amin()),
            tau_fraction=float((p[:, JOINT_TORQUE].abs()/task.tgi_geometry.limit).max()),
            residual_fraction=float(residual.abs().max()), saturated=int((residual.abs()>.95).sum()),
            model_dx_error=float((task.world_position(predicted)-pos)[0, 0]),
            model_vx_error=float(predicted.physical[0, 4]-p[0, 4]),
            support_mismatch=int((supporting_feet(predicted.physical)!=supporting_feet(p)).sum()),
            contributions={k:float(v[0])*task.dt for k,v in env.reward_manager.rates.items()}))
        if bool(term | trunc):
            break
    return dict(checkpoint=str(checkpoint), seed=101, stalled=bool(adapter.last_stalled),
                terminated=bool(term), seconds=tick*task.dt, trace=trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    env, policy = make_playback("Unitree-A2-SuperMimic-Course", checkpoint_file=args.checkpoint,
                                num_envs=1, device="cpu", evaluation_seed=0)
    try:
        result = inspect(env, policy, args.checkpoint)
        with args.output.open("x") as stream:
            json.dump(result, stream, allow_nan=False)
    finally:
        env.close()
