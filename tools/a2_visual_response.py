# Copyright (c) 2026-2027 zh
"""用相同控制序列比较新物理回合与 TGI 的开环误差、局部动作响应和路径梯度。

示例（项目 Python 环境）：
python -B -m tools.a2_visual_response --checkpoint logs/visual_run/latest.pt \
    --device cpu --num-envs 8 --horizon 8 --out logs/a2_visual_response/20261229_1600
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import torch

from src.tasks.locomotion.a2_stairs.route import Failure, M
from src.tasks.locomotion.a2_visual.environment import Environment
from src.tasks.locomotion.a2_visual.expert import ExpertBank
from src.tasks.locomotion.a2_visual.learning import VisualConfig
from src.tasks.locomotion.a2_visual.policy import VisualActor
from src.tasks.locomotion.a2_visual.runner import FORMAT
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
    CONTACT_FOUND, FOOT_CONTACT_FORCE, JOINT_OFFSET, LEG_CONTACT_FORCE,
)
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_model import A2ImpulseModel


def measures(p, direction):
    """每条轨迹的连续响应。接触布尔值仅用于离散评估，不参与梯度对照。"""
    return {
        "vx_mps": p[:, 4],
        "joint_projection_rad": (p[:, JOINT_OFFSET]*direction).sum(-1),
        "vertical_load_n": -p[:, FOOT_CONTACT_FORCE][:, 2::3].mean(-1),
    }


def agreement(physical, predicted, gradient, minimum):
    """差分过小的物理样本不参与符号判断，零梯度算作未命中。"""
    if not all(torch.isfinite(t).all() for t in (physical, predicted, gradient)):
        raise FloatingPointError("Nonfinite response")
    mask = physical.abs() >= minimum
    if not mask.any():
        return dict(eligible=0, excluded=len(mask))
    p, m, g = (t[mask] for t in (physical, predicted, gradient))
    return dict(eligible=len(p), excluded=len(mask)-len(p),
                physics_vs_model_fd=float((p.sign() == m.sign()).float().mean()),
                physics_vs_gradient=float((p.sign() == g.sign()).float().mean()),
                model_fd_vs_gradient=float((m.sign() == g.sign()).float().mean()),
                median_absolute_physics_fd=float(p.abs().median()),
                median_absolute_model_fd=float(m.abs().median()),
                median_absolute_gradient=float(g.abs().median()))


def baseline(p, m):
    observed, estimated = p[:, CONTACT_FOUND] > .5, m[:, CONTACT_FOUND] > .5
    return dict(joint_rmse_rad=float((m[:, JOINT_OFFSET]-p[:, JOINT_OFFSET]).square().mean().sqrt()),
                vx_rmse_mps=float((m[:, 4]-p[:, 4]).square().mean().sqrt()),
                foot_force_mae_n=float((m[:, FOOT_CONTACT_FORCE]-p[:, FOOT_CONTACT_FORCE]).abs().mean()),
                contact_tp=int((estimated & observed).sum()), contact_fp=int((estimated & ~observed).sum()),
                contact_fn=int((~estimated & observed).sum()), contact_tn=int((~estimated & ~observed).sum()),
                physics_leg_peak_n=float(p[:, LEG_CONTACT_FORCE].max()),
                model_leg_peak_n=float(m[:, LEG_CONTACT_FORCE].max()))


def pack(task, states):
    return dict(physical=torch.stack([s.physical for s in states]),
                terminal=torch.stack([task.terminal(s) for s in states]),
                failure=torch.stack([task.route(s)[:, M.FAIL].long() for s in states]))


@torch.no_grad()
def simulate(env, start, actions):
    env.resume(deepcopy(start))
    if not torch.equal(env.history, start["history"]) or not torch.equal(env.state.data, start["state"]):
        raise RuntimeError("Snapshot history or state changed on restore")
    return pack(env.task, [env.step(a)[0] for a in actions])


def predict(model, state, actions):
    states = []
    for action in actions:
        state, _, _ = model.transition(state, action)
        states.append(state)
    return pack(model.task, states)


def valid_mask(trajectory):
    # 终态本身有效，之后复位或越过终态的样本一律排除。
    terminal = trajectory["terminal"]
    count = terminal.long().cumsum(0)
    return count == terminal.long()


@torch.no_grad()
def schedule(env, actor, prefix, horizon):
    task = env.task
    env.reset()

    def policy():
        state = env.state
        return actor(env.history, task.map_tensor(state), task.reference(state), task.branch(state).bool())

    for _ in range(prefix):
        if env.step(policy())[2].any():
            raise ValueError("Prefix reached a terminal state; shorten --prefix")
    start = deepcopy(env.snapshot())
    actions = []
    for _ in range(horizon):
        actions.append(policy())
        env.step(actions[-1])
    return start, torch.stack(actions)


def diagnose(env, actor, model, args):
    start, actions = schedule(env, actor, args.prefix, args.horizon)
    direction = torch.nn.functional.normalize(torch.randn_like(actions[0]), dim=1)
    env.resume(deepcopy(start))
    initial = env.state.detached_clone()
    # 先确定动作序列。基线和 ± 扰动都复用同一段动作，仅改首拍，不再反馈给策略。
    trajectories = {}
    for name, k in (("base", 0), ("positive", 1), ("negative", -1)):
        command = actions.clone()
        command[0] += k*args.epsilon*direction
        trajectories["physics_"+name] = simulate(env, start, command)
        if k:
            with torch.no_grad():
                trajectories["model_"+name] = predict(model, initial, command)
    first = actions[0].clone().requires_grad_(True)
    graph = predict(model, initial, (first, *actions[1:]))
    trajectories["model_base"] = {k: t.detach() for k, t in graph.items()}
    valid = {k: valid_mask(v) for k, v in trajectories.items()}
    all_valid = torch.stack(list(valid.values())).all(0)
    summary, gradients = {}, {}
    for step in sorted({1, 8, args.horizon} | ({16} if args.horizon >= 16 else set())):
        t = step - 1
        live = valid["physics_base"][t] & valid["model_base"][t]
        keep = all_valid[t]
        row = dict(valid_baseline=int(live.sum()), valid_perturbations=int(keep.sum()))
        if live.any():
            row["baseline"] = baseline(trajectories["physics_base"]["physical"][t, live],
                                       trajectories["model_base"]["physical"][t, live])
        if keep.any():
            response, gradients[t] = {}, {}
            metrics = {name: measures(trace["physical"][t], direction) for name, trace in trajectories.items()}
            for label, value in measures(graph["physical"][t], direction).items():
                gradient, = torch.autograd.grad(value.sum(), first, retain_graph=True)
                tangent = (gradient*direction).sum(-1)
                gradients[t][label] = tangent.detach()
                fd = [(metrics[source+"_positive"][label]-metrics[source+"_negative"][label])/(2*args.epsilon)
                      for source in ("physics", "model")]
                # 最小可辨别差值为 1e-5 m/s、1e-5 rad 或 0.01 N，过滤浮点舍入。
                floor = (1e-2 if label == "vertical_load_n" else 1e-5)/(2*args.epsilon)
                response[label] = agreement(fd[0][keep], fd[1][keep], tangent[keep], floor)
            row["directional_derivative"] = response
        summary[step] = row
    endings = {}
    for name, trace in trajectories.items():
        mask = valid[name] & trace["terminal"]
        endings[name] = {f.name: int((trace["failure"][mask] == int(f)).sum()) for f in Failure}
    torch.save(dict(actions=actions, direction=direction, start=start, trajectories=trajectories, gradients=gradients),
               args.out / "trace.pt")
    return dict(horizons=summary, first_terminal=endings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=623002)
    p.add_argument("--prefix", type=int, default=4)
    p.add_argument("--epsilon", type=float, default=.05)
    p.add_argument("--horizon", type=int, choices=(8, 16, 32), default=8)
    args = p.parse_args()
    if not 0 < args.epsilon <= 1 or args.prefix < 0:
        p.error("Invalid perturbation scale or prefix")
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if data["format"] != FORMAT or "model" not in data or "actor" not in data:
        p.error("Expected the complete A2 visual training snapshot")
    experiment = data["experiment"]
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    bank = ExpertBank.load(experiment["expert"], device)
    if experiment["lengths"] != bank.lengths.tolist() or experiment["geometry"] != bank.geometry.tolist():
        raise ValueError("Expert metadata changed")
    args.out.mkdir(exist_ok=False, parents=True)
    levels = data["rollout"]["curriculum"]["levels"]
    env = Environment(args.num_envs, args.device, args.seed, bank=bank, training=False,
                      courses=tuple(experiment["courses"]), levels=levels)
    try:
        if asdict(env.task.spec) != data["spec"]:
            raise ValueError("Unexpected state layout")
        config = VisualConfig(**data["config"])
        actor = VisualActor(env.task.spec, config).to(device).eval().requires_grad_(False)
        model = A2ImpulseModel(env.task, config.wm_hidden).to(device).eval().requires_grad_(False)
        actor.load_state_dict(data["actor"])
        model.load_state_dict(data["model"])
        results = diagnose(env, actor, model, args)
    finally:
        env.close()
    report = dict(options=vars(args), iteration=data["iteration"], smoke=experiment["smoke"],
                  levels=levels, expert=experiment["expert"], **results)
    text = json.dumps(report, default=str, indent=2, allow_nan=False)
    (args.out / "report.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
