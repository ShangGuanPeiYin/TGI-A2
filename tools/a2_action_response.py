# Copyright (c) 2026-2027 zh
"""内容：对冻结的 A2 世界模型与 MuJoCo Warp 比较首个动作的开环响应。

用法：
    python tools/a2_action_response.py <运行目录>/model_100.pt --device cuda:0
    python tools/a2_action_response.py <检查点> --family open_stairs --level 5 --first-tread --warm-steps 5 15
在同一路线同位姿重置26个世界，冻结策略给出基准动作序列；仅第一步改变一个关节。
报告有限差分、两条重复基线的数值差和信号清晰的方向数。诊断窗口不含 Critic 自举。
"""

import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.supermimic.interfaces import append_history
from src.tasks.locomotion.go2_supermimic.mdp.a2_course import APPROACH, FAMILIES, RISES
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN, JOINT_NAMES
from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import make_go2_supermimic_env
from src.tasks.locomotion.go2_supermimic.rl.world_model import Go2WorldModel


def derivative(samples, n, epsilon):
    return (samples[2:2+n] - samples[2+n:]) / (2 * epsilon)


def cosine(a, b):
    norm = a.norm() * b.norm()
    return float((a * b).sum() / norm) if norm > 1.e-12 else None


@torch.no_grad()
def compare(env, actor, model, args, warm):
    task = env.task
    env.terrain_curriculum.set_route(FAMILIES.index(args.family), args.level)
    env.set_play_commands((args.vx, 0., 0.))
    state = env.reset()
    frame = task.observe(state.index(slice(0, 1)), noisy=False)
    history = frame[:, None].repeat(1, task.spec.history_length, 1)
    for step in range(warm):
        a = actor(history).expand(env.num_envs, -1).contiguous()
        result = env.step(a)
        if (result.terminated | result.truncated).any():
            return {"warm_steps": warm, "valid": False, "reason": "episode ended during warmup", "step": step + 1}
        state = result.final_state
        history = append_history(history, task.observe(state.index(slice(0, 1)), noisy=False))

    # 各环境用同一地形和同一原点；将初始差异另行报告，避免误把重置噪声作为动作响应。
    spread = max(float((v - v[:1]).abs().max()) for v in task.generalized_state(state))
    if spread > 1.e-5:
        return {"warm_steps": warm, "valid": False, "reason": "initial states differ", "initial_spread": spread}
    generalized = task.generalized_state(state.index(slice(0, 1)))
    limbs, _ = task.kinematics(*generalized)
    feet_local = limbs[0, -4:] - state.context[0, CONTEXT_ORIGIN]
    start = {"feet_xyz_relative_to_tile_origin": feet_local.tolist(),
             "feet_contact": state.physical[0, CONTACT_FOUND].tolist()}
    n = task.spec.action_dim
    eye = args.epsilon * torch.eye(n, device=env.device)
    delta = torch.cat((eye.new_zeros((2, n)), eye, -eye))
    prediction = state.detached_clone()
    real_return = torch.zeros(env.num_envs, dtype=torch.float64, device=env.device)
    model_return = torch.zeros_like(real_return)
    survival = torch.ones_like(real_return)
    measures = []
    for t in range(args.horizon):
        action = actor(history).expand(env.num_envs, -1).contiguous()
        if t == 0:
            action = action + delta
        result = env.step(action)
        if (result.terminated | result.truncated).any():
            return {"warm_steps": warm, "valid": False, "reason": "episode ended in perturbation window",
                    "step": t + 1, "measurements": measures}
        next_prediction = model(prediction, action)
        failed = task.soft_termination(next_prediction)
        reward = task.reward(prediction, action, next_prediction, failed)
        discount = env.cfg.algo.gamma ** t
        real_return += discount * result.reward.double()
        model_return += discount * survival * reward.double()
        survival *= 1. - failed.double()
        prediction = next_prediction
        sim_slope = derivative(real_return, n, args.epsilon)
        pred_slope = derivative(model_return, n, args.epsilon)
        repeat = (real_return[0] - real_return[1]).abs()
        # 使用重复基线差，以及浮点奖励精度下限来筛选可辨别的中心差分。
        signal = (2 * args.epsilon * sim_slope.abs()) > torch.maximum(3 * repeat, repeat.new_tensor(1.e-7))
        sim_velocity = task.tracking_velocity(result.final_state)
        pred_velocity = task.tracking_velocity(prediction)
        real_vel = derivative(sim_velocity, n, args.epsilon)
        model_vel = derivative(pred_velocity, n, args.epsilon)
        measures.append({
            "horizon": t + 1, "baseline_return_repeat_error": float(repeat),
            "baseline_velocity_repeat_error": float((sim_velocity[0] - sim_velocity[1]).norm()),
            "return_cosine": cosine(sim_slope, pred_slope),
            "return_sign_agree": int(((sim_slope * pred_slope > 0) & signal).sum()),
            "return_resolved_directions": int(signal.sum()),
            "tracking_velocity_response_cosine": cosine(real_vel, model_vel),
            "physical_return_per_action": sim_slope.tolist(), "model_return_per_action": pred_slope.tolist(),
        })
        frame = task.observe(result.final_state.index(slice(0, 1)), noisy=False)
        history = append_history(history, frame)
    return {"warm_steps": warm, "initial_spread": spread, "valid": True, "start": start, "measurements": measures}


def main():
    parser = argparse.ArgumentParser(description="Compare frozen A2 model action responses against MuJoCo Warp.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epsilon", type=float, default=.05)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--warm-steps", type=int, nargs="+", default=[5, 15, 25])
    parser.add_argument("--vx", type=float, default=.45)
    parser.add_argument("--family", choices=FAMILIES, default="flat")
    parser.add_argument("--level", type=int, choices=range(len(RISES)), default=0)
    parser.add_argument("--first-tread", action="store_true",
                        help="Start with forefeet over the first stair and raise the base by the riser height.")
    parser.add_argument("--seed", type=int, default=1042)
    args = parser.parse_args()
    if args.epsilon <= 0 or args.horizon <= 0 or min(args.warm_steps) < 0:
        parser.error("epsilon and horizon must be positive and warm steps non-negative")
    if args.first_tread and args.family != "open_stairs":
        parser.error("--first-tread requires --family open_stairs")
    source = load_playback_source(args.checkpoint)
    cfg = source.cfg
    if cfg.robot_name != "a2":
        parser.error("Expected an A2 checkpoint with its task_config.json")
    cfg.env.num_envs = 2 + 2 * len(JOINT_NAMES)
    cfg.env.seed = args.seed
    cfg.domain_randomization.enabled = False
    cfg.reset.base_offset = {"pose_range": {}, "velocity_range": {}}
    if args.first_tread:
        # 前脚落在踏板范围内，初始整机抬高当前级别的步高；报告各脚位置与接触供核验。
        x = APPROACH - .18
        z = RISES[args.level]
        cfg.reset.base_offset["pose_range"] = {"x": (x, x), "z": (z, z)}
    cfg.reset.joint_offset = {"position_range": (0., 0.), "velocity_range": (0., 0.)}
    cfg.commands.resampling_time = (60., 60.)
    cfg.commands.heading_range = (0., 0.)
    cfg.runner.cuda_graph = False
    env = make_go2_supermimic_env(cfg, device=args.device, play=True)
    try:
        actor = build_playback_policy(source, env)
        model = Go2WorldModel(env.task, tuple(source.checkpoint["config"]["wm_hidden"])).to(env.device).eval()
        model.load_state_dict(source.checkpoint["world_model"], strict=True)
        print(json.dumps({"checkpoint": str(args.checkpoint), "iteration": source.checkpoint["iteration"],
                          "device": args.device, "seed": args.seed, "joint_order": JOINT_NAMES, "vx": args.vx,
                          "family": args.family, "level": args.level, "first_tread": args.first_tread, "epsilon": args.epsilon,
                          "horizon": args.horizon, "step_seconds": env.step_dt}))
        valid = False
        for warm in args.warm_steps:
            row = compare(env, actor, model, args, warm)
            print(json.dumps(row, allow_nan=False), flush=True)
            valid |= row["valid"]
        if not valid:
            raise SystemExit("No complete matched window was available")
    finally:
        env.close()


if __name__ == "__main__":
    main()
