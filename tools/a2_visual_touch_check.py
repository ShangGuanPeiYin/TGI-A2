# Copyright (c) 2026-2027 zh
"""在预留的前后足落地时间窗内核对 TGI 预测、实际接触与首拍动作梯度。

项目 Python 环境示例：
python -B -m tools.a2_visual_touch_check --checkpoint logs/train/latest.pt \
    --windows logs/pd_windows/pd_windows.pt --out logs/response/touch
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import torch

from src.tasks.locomotion.a2_stairs.route import Failure, contacts
from src.tasks.locomotion.a2_visual.course import DOWN, UP
from src.tasks.locomotion.a2_visual.supervision import separate_holdout
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN
from tools import a2_visual_response as response
from tools.a2_visual_pd_windows import HORIZON, WARM, restore


def touches(bank, clips, course, branch, holdout):
    """每种方向分别选先行足与跟进足的首个实际承重时刻，校验测试时段已排除。"""
    target = torch.where(course == UP, 1., bank.geometry[clips, 2]-1)
    pair = torch.where((course == UP) ^ branch.bool(), 0, 2)
    times, feet = [], []
    for i, k in enumerate(clips.tolist()):
        h, tread, count = bank.geometry[k]
        xyz = bank.feet[k]
        supported = bank.contact[k] & ((xyz[..., 2]-.032-h*target[i]).abs() < .03)
        supported &= ((xyz[..., 0]/tread).floor()+1).clamp(0, count) == target[i]
        tick, leg = supported[:, pair[i]:pair[i]+2].nonzero()[0].tolist()
        if not any(a <= tick-5-WARM and b >= tick-2+HORIZON for a, b in holdout[k]):
            raise ValueError(f"Missing independent touch interval for clip {k} at tick {tick}")
        times.append(tick)
        feet.append(int(leg+pair[i]))
    return torch.tensor(times), torch.tensor(feet), target


def contact_ticks(trajectory, state, task, legs, target):
    """终止当拍仍可统计，未触地或终止后才触地记为 HORIZON+1。"""
    hit = []
    ids = torch.arange(len(legs))
    for p in trajectory["physical"]:
        _, _, level, loaded, _ = contacts(p, state.context[:, CONTEXT_ORIGIN], task.route(state), .4)
        hit.append(loaded[ids, legs] & (level[ids, legs] == target))
    observed = torch.stack(hit) & response.valid_mask(trajectory)
    return torch.where(observed, torch.arange(1, HORIZON+1)[:, None], HORIZON+1).amin(0)


def diagnose(env, model, actions, legs, target, epsilon):
    """固定起始历史和动作序列，只在第一拍沿同一随机方向作正、负扰动。"""
    task, ids = env.task, env.ids
    initial = env.state.detached_clone()
    start = deepcopy(env.snapshot())
    direction = torch.nn.functional.normalize(torch.randn_like(actions[0]), dim=1)
    traces = {}
    for mark, sign in (("base", 0), ("plus", 1), ("minus", -1)):
        u = actions.clone()
        u[0] += epsilon*sign*direction
        traces["true"+mark] = response.simulate(env, start, u)
        if sign:
            with torch.no_grad():
                traces["model"+mark] = response.predict(model, initial, u)
    first = actions[0].clone().requires_grad_(True)
    graph = response.predict(model, initial, (first, *actions[1:]))
    traces["modelbase"] = {key: value.detach() for key, value in graph.items()}
    valid = {key: response.valid_mask(trace) for key, trace in traces.items()}
    both = valid["truebase"] & valid["modelbase"]
    all_valid = torch.stack(list(valid.values())).all(0)
    real, predicted = (contact_ticks(traces[k], initial, task, legs, target) for k in ("truebase", "modelbase"))

    def measures(p):
        values = response.measures(p, direction)
        values["target_force_n"] = -p[:, response.FOOT_CONTACT_FORCE].view(-1, 4, 3)[ids, legs, 2]
        return values

    rows = {}
    for name, idx in (("first", torch.zeros_like(ids)), ("support", (real-1).clamp_max(HORIZON-1)),
                      ("end", torch.full_like(ids, HORIZON-1))):
        actual = real <= HORIZON if name == "support" else torch.ones_like(ids, dtype=torch.bool)
        live = actual & both[idx, ids]
        keep = actual & all_valid[idx, ids]
        row = dict(valid=int(live.sum()), perturbed_valid=int(keep.sum()))
        rows[name] = row
        if live.any():
            row["baseline"] = response.baseline(traces["truebase"]["physical"][idx, ids][live],
                                                traces["modelbase"]["physical"][idx, ids][live])
        if keep.any():
            signs = {}
            values = {key: measures(trace["physical"][idx, ids]) for key, trace in traces.items()}
            for key, measure in measures(graph["physical"][idx, ids]).items():
                grad, = torch.autograd.grad(measure.sum(), first, retain_graph=True)
                tangent = (grad*direction).sum(-1)
                fd = [(values[k+"plus"][key]-values[k+"minus"][key])/(2*epsilon) for k in ("true", "model")]
                floor = (.01 if key.endswith("_n") else 1e-5)/(2*epsilon)
                signs[key] = response.agreement(fd[0][keep], fd[1][keep], tangent[keep], floor)
            row["signs"] = signs
    failures = {}
    for k in ("truebase", "modelbase"):
        failed = traces[k]["failure"][valid[k] & traces[k]["terminal"]]
        failures[k] = {f.name: int((failed == f).sum()) for f in Failure if (failed == f).any()}
    grouped = {}
    for i, name in enumerate(("up_front", "down_rear", "up_rear", "down_front")):
        w = slice(i*4, (i+1)*4)
        grouped[name] = dict(legs=legs[w].tolist(), expected=list(range(2, 6)),
                             physical=real[w].tolist(), model=predicted[w].tolist())
    matched = (real <= HORIZON) & (predicted <= HORIZON) & ((real-predicted).abs() <= 1)
    return dict(n=env.n, missing_touch_code=HORIZON+1, tick=grouped, physical_touch=int((real <= HORIZON).sum()),
                model_touch=int((predicted <= HORIZON).sum()), both_within_one_tick=int(matched.sum()),
                first_terminals=failures, metrics=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--windows", type=Path, required=True, help="PD windows with adjacent route.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--levels", type=int, nargs="+", choices=(0, 7, 11), default=[0, 7, 11])
    p.add_argument("--seed", type=int, default=623002)
    p.add_argument("--epsilon", type=float, default=.05)
    args = p.parse_args()
    if not 0 < args.epsilon <= 1:
        p.error("Invalid perturbation scale")
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if data["format"] != response.FORMAT or "model" not in data:
        raise ValueError("Expected complete visual training snapshot")
    windows = torch.load(args.windows, map_location="cpu", weights_only=True, mmap=True)
    replay = torch.load(args.windows.parent/"route.pt", map_location="cpu", weights_only=True, mmap=True)
    exp = data["experiment"]
    if "pd_windows" in exp and str(args.windows.resolve()) != exp["pd_windows"]["path"]:
        raise ValueError("Checkpoint trained with a different PD dataset")
    if windows["expert"] != exp["expert"] or replay["bank"] != exp["expert"]:
        raise ValueError("MPC source mismatch")
    separate_holdout(windows["clip"], windows["tick"], windows["holdout"])
    directory = Path(exp["expert"])
    bank = response.ExpertBank.load(directory, "cpu")
    paths = [directory.parent/f.stem for f in sorted(directory.glob("*.npz"))]
    if bank.lengths.tolist() != exp["lengths"] or bank.geometry.tolist() != exp["geometry"]:
        raise ValueError("MPC bank changed")
    cfg = response.VisualConfig(**data["config"])
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for level in args.levels:
        env = response.Environment(16, "cpu", args.seed, bank=bank, training=False, courses=(UP, DOWN),
                                   levels=(0, level, level, 0))
        try:
            if data["spec"] != asdict(env.task.spec):
                raise ValueError("Unexpected state layout")
            model = response.A2ImpulseModel(env.task, cfg.wm_hidden).eval().requires_grad_(False)
            model.load_state_dict(data["model"])
            course, assigned = env.curriculum.assignment(env.ids)
            clips = bank.select(course, assigned)
            tick, legs, target = touches(bank, clips, course, env.branch, windows["holdout"])
            starts = tick-(env.ids % 4+2)-WARM
            actions = restore(env, replay, paths, clips, starts)
            results[level] = diagnose(env, model, actions, legs, target, args.epsilon)
        finally:
            env.close()
    report = dict(options=vars(args), iteration=data["iteration"], smoke=exp["smoke"], bank=exp["expert"],
                  pd=dict(seed=args.seed, epsilon=args.epsilon, prelude_real_pd_ticks=WARM, horizon=HORIZON,
                          source="offline_MPC_equivalent_PD_not_actor", windows=results))
    content = json.dumps(report, indent=2, default=str, allow_nan=False)
    (args.out/"report.json").write_text(content)
    print(content)


if __name__ == "__main__":
    main()
