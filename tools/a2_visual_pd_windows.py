# Copyright (c) 2026-2027 zh
"""以 MPC 姿态和电机历史为起点，在 MjLab 采集真实 PD 接触转移。

示例：OMP_NUM_THREADS=1 python -B -m tools.a2_visual_pd_windows \
    --bank logs/a2_visual_experts/20261229_1531_verified/bank \
    --out logs/a2_visual_pd_windows/20261229_1708 --prepare
在同一输出目录运行 --part 0 到 --part 5，最后用 --join 汇总。
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch

from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.a2_stairs.route import M, Phase
from src.tasks.locomotion.a2_visual import motor
from src.tasks.locomotion.a2_visual.course import DOWN, FLAT, ROUND, UP
from src.tasks.locomotion.a2_visual.environment import Environment
from src.tasks.locomotion.a2_visual.expert import ExpertBank
from src.tasks.locomotion.a2_visual.task import BRANCH, FRAME, PRACTICE
from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import support_latch
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN, ELAPSED_TIME, PREVIOUS_ACTION
from tools.a2_visual_route_check import trajectory


FORMAT = "a2_visual_pd_windows_v1"
WARM, HORIZON = 6, 8
PARTS = 6


@torch.no_grad()
def prepare(env, args):
    """按任务实际状态机逐步恢复课程、指令、等级与参考时钟。"""
    task = env.task
    bank = task.bank
    files = sorted(args.bank.glob("*.npz"))
    clips = torch.arange(len(files))
    rows = env.terrain_rows[clips]
    origins = env.origins[rows]
    layout = task.surface.layouts[rows]
    records = [trajectory(task, args.bank.parent / f.stem, bank, k, origins[k]) for k, f in enumerate(files)]
    data = torch.nn.utils.rnn.pad_sequence(records)
    pairs = [(0, 1)] + [(c, l) for c in (UP, DOWN, ROUND) for l in range(12)]
    course, level = torch.tensor(pairs).T
    if not torch.equal(bank.select(course, level), clips):
        raise ValueError("Expected full bank sorted by course and level")
    context = data.new_zeros(len(clips), task.spec.context_dim)
    context[:, CONTEXT_ORIGIN] = origins
    context[:, CONTEXT_ORIGIN.start] += (layout[:, 0]-1).relu()*layout[:, 2]/2
    state = task.start(data[0], context, layout, torch.zeros_like(clips), course, level, clips)
    trace = data.new_zeros(len(data), len(clips), len(M)+8)
    ends = torch.zeros_like(clips)
    while True:
        t = int(task.route(state)[0, M.CLOCK])
        trace[t] = torch.cat((task.route(state), state.command, state.memory[:, FRAME:FRAME+1],
                              state.memory[:, -4:]), -1)
        done = task.terminal(state)
        ends[(ends == 0) & done] = t
        if (ends > 0).all() or t == len(data)-1:
            break
        nxt = state.detached_clone()
        nxt.physical.copy_(data[t+1])
        task._route_step(state, nxt)
        nxt.memory[:, -4:] = support_latch(nxt.physical, task.support_latch(state))
        state = nxt
    if not (trace[ends, clips, M.PHASE] == Phase.SUCCESS).all():
        raise ValueError("Route replay failed")
    torch.save(dict(trace=trace, physical=data, course=course, level=level, ends=ends,
                    origins=origins, bank=str(args.bank.resolve())), args.out/"route.pt")
    print("Prepared", len(files), "clips", flush=True)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=623004)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--part", type=int, choices=range(PARTS))
    group.add_argument("--join", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    if args.prepare:
        args.out.mkdir(parents=True, exist_ok=False)
        bank = ExpertBank.load(args.bank, "cpu")
        env = Environment(8, "cpu", args.seed, bank=bank, training=False)
        try:
            prepare(env, args)
        finally:
            env.close()
    elif args.join:
        join(args)
    else:
        generate(args)
    print("Wall seconds", time.monotonic()-start, flush=True)


def candidates(bank, replay, part):
    """每个时间窗含 6 拍预热、8 拍采集。E3 独立触地前 11 至后 6 拍不参与。"""
    result, excluded = [], {}
    for clip, (course, level, end) in enumerate(zip(replay["course"].tolist(), replay["level"].tolist(),
                                                   replay["ends"].tolist(), strict=True)):
        if course != FLAT and level % PARTS != part:
            continue
        phase = replay["trace"][:end, clip, M.PHASE]
        x = bank.feet[clip, :end, :, 0]
        z = bank.feet[clip, :end, :, 2]-.032
        support = bank.contact[clip, :end]
        onset = support & ~torch.roll(support, 1, 0)
        events = []
        holdout = []
        h, r, count = bank.geometry[clip].tolist()
        if course == FLAT:
            events = [(int(t), int(i)) for t, i in onset.nonzero()[part::PARTS]]
        else:
            layer = (x/r).floor().add(1).clamp(0, count)
            rising = (phase <= Phase.UP)[:, None] & (layer > 0)
            falling = ((phase == Phase.RETURN) | (phase == Phase.DOWN))[:, None] & (layer < count)
            steps = onset & (rising | falling) & ((z-layer*h).abs() <= .03)
            if level == 0 or level >= 7:
                # 同尺寸不同级数可能复用首步。L7 到 L11 及往返均隔离先行足和跟进足。
                for mask, target in ((rising, 1), (falling, count-1)):
                    for j in (0, 2):
                        hit = (steps & mask & (layer == target))[:, j:j+2].any(1).nonzero()
                        if len(hit):
                            t = int(hit[0])
                            holdout.append((t-11, t+6))
            if course != ROUND:
                events = [(int(t), int(i)) for t, i in steps.nonzero()]
            else:
                for goal in (Phase.PLATFORM, Phase.STOP, Phase.RETURN, Phase.DOWN, Phase.EXIT):
                    ticks = (phase == goal).nonzero().flatten()
                    if len(ticks):
                        for t in (ticks[0], ticks[len(ticks)//2], ticks[-1]-12):
                            events.append((int(t), -1))
        excluded[clip] = holdout
        viable = []
        for i, (event, leg) in enumerate(events):
            tick = event-2-i % 4
            if tick < 32 or tick+HORIZON >= end:
                continue
            if any(tick-WARM-1 <= b and tick+HORIZON >= a for a, b in holdout):
                continue
            viable.append((clip, tick, leg))
        if len(viable) > 12:
            viable = [viable[i] for i in np.linspace(0, len(viable)-1, 12).round().astype(int)]
        if not viable:
            raise ValueError(f"No windows for clip {clip}")
        result.extend(viable)
    return result, excluded


def servo_inputs(task, paths, clips, tick):
    """原电机队列按子步恢复。每个关节目标在一个策略周期内固定，以十子步最小二乘求得。"""
    geo = task.tgi_geometry
    actions = torch.empty(WARM+HORIZON+1, len(tick), 12)
    queue = torch.empty(len(tick), 36)
    for k in clips.unique().tolist():
        ids = (clips == k).nonzero().flatten()
        j = tick[ids]*motor.SUBSTEPS
        times = j[:, None]+torch.arange(-motor.SUBSTEPS, (WARM+HORIZON)*motor.SUBSTEPS)
        with np.load(paths[k]/"raw.npz", allow_pickle=False) as raw:
            values = {name: torch.from_numpy(raw[name]).float() for name in ("sent", "torque", "qpos", "qvel")}
        queue[ids] = torch.cat((values["sent"][j-2], values["sent"][j-1], values["torque"][j-1]), -1)
        target = values["qpos"][times, 7:] + (values["sent"][times]+geo.kd*values["qvel"][times, 6:])/geo.kp
        target = target.reshape(len(ids), -1, motor.SUBSTEPS, 12).mean(2)
        actions[:, ids] = ((target-task.default_joint_pos)/geo.scale).transpose(0, 1)
    return queue, actions


@torch.no_grad()
def restore(env, replay, paths, clip, tick):
    task, sim, bank = env.task, env.raw.sim, env.task.bank
    env.reset(rows=clip)
    env.course[:] = replay["course"][clip]
    env.levels[:] = replay["level"][clip]
    origin = env.origins[env.terrain_rows[clip]]
    torch.testing.assert_close(origin, replay["origins"][clip], rtol=0, atol=0)
    state = task.start(env.state.physical, env.state.context, task.surface.layouts[env.terrain_rows[clip]],
                       env.branch, env.course, env.levels, clip)
    state.memory[:, PRACTICE] = 1.
    queue, actions = servo_inputs(task, paths, clip, tick)
    # 用完整有效期以前的 MPC 位姿重建扫描队列，同一批次允许不同扫描相位。
    for lag in reversed(range(26)):
        t = tick-lag
        state.physical.copy_(replay["physical"][t, clip])
        state.memory[:, ELAPSED_TIME] = t*task.dt
        task.deliver(state.memory)
        if (t % 5 == 0).any():
            sim.data.qpos[:] = bank.qpos[clip, t]
            sim.data.qpos[:, :3] += origin
            sim.data.qvel[:] = bank.qvel[clip, t]
            sim.forward()
            sim.sense()
            task.capture_lidar(env.raw, state, slice(None))
    trace = replay["trace"][tick, clip]
    task.route(state).copy_(trace[:, :len(M)])
    state.command.copy_(trace[:, len(M):len(M)+3])
    state.memory[:, FRAME] = trace[:, -5]
    state.memory[:, -4:] = trace[:, -4:]
    state.memory[:, PREVIOUS_ACTION] = actions[0]
    state.memory[:, task.motor_slot] = queue
    sim.data.qpos[:] = bank.qpos[clip, tick]
    sim.data.qpos[:, :3] += origin
    sim.data.qvel[:] = bank.qvel[clip, tick]
    sim.data.time[:] = (tick*task.dt).reshape_as(sim.data.time)
    sim.data.qacc_warmstart.zero_()
    sim.data.ctrl[:, task.actuator_ids] = queue[:, -12:]
    sim.forward()
    sim.sense()
    env.state = state
    env.raw.episode_length_buf.copy_(tick)
    motor.restore_motors(env.raw.scene["robot"], queue)
    for action in actions[1:WARM+1]:
        if env.step(action)[2].any():
            raise RuntimeError("Unexpected terminal during PD warmup")
    return actions[WARM+1:]


@torch.no_grad()
def collect(env, actions, mode, legs, tick):
    task = env.task
    snap = deepcopy(env.snapshot())
    # 只有采集时扰动，不修改初态。压力样本解除跟踪以覆盖真实边缘接触与失稳。
    noise = torch.randn_like(actions)*.10
    actions = actions + noise*(mode == 1)[None, :, None]
    load = torch.randn_like(actions[:1])*1.25
    actions += load*(mode == 2)[None, :, None]
    targets, ends = [], []
    for a in actions:
        final, _, done = env.step(a)
        targets.append(final.data)
        ends.append(done)
    done = torch.stack(ends, 1)
    valid = torch.cat((torch.ones_like(done[:, :1]), (~done[:, :-1]).cumprod(1).bool()), 1)
    state = TaskState.from_flat(snap["state"], snap["widths"])
    clips, frame = task.indices(state)
    return dict(initial=state.data, actions=actions.transpose(0, 1).contiguous(), targets=torch.stack(targets, 1),
                valid=valid, terminated=done & valid, course=task.course(state), level=task.level(state),
                clip=clips, frame=frame, tick=tick, histories=snap["history"], physics=snap["physics"],
                mode=mode, foot=legs)


def generate(args):
    output = args.out/f"part{args.part}.pt"
    if output.exists():
        raise FileExistsError(output)
    replay = torch.load(args.out/"route.pt", map_location="cpu", mmap=True, weights_only=True)
    if replay["bank"] != str(args.bank.resolve()):
        raise ValueError("Preparation used a different bank")
    paths = [args.bank.parent/f.stem for f in sorted(args.bank.glob("*.npz"))]
    bank = ExpertBank.load(args.bank, "cpu")
    windows, excluded = candidates(bank, replay, args.part)
    # 同一时刻的名义动作、弱扰动、较大偏置分别采集，只有名义行用于练习起点。
    clip, tick, leg = torch.tensor(windows).repeat(3, 1).T
    mode = torch.arange(3).repeat_interleave(len(windows))
    if len(clip) % 2:
        clip, tick, leg, mode = (torch.cat((x, x[-1:])) for x in (clip, tick, leg, mode))
    print("Collecting", len(clip), "real PD windows", flush=True)
    env = Environment(len(clip), "cpu", args.seed+args.part, bank=bank, training=False)
    try:
        actions = restore(env, replay, paths, clip, tick-WARM)
        batch = collect(env, actions, mode, leg, tick)
        batch.update(format=FORMAT, widths=env.state.widths, expert=replay["bank"],
                     source_bank=replay["bank"], holdout=excluded, seed=args.seed+args.part)
        torch.save(batch, output)
    finally:
        env.close()


def coverage(batch):
    from src.tasks.locomotion.a2_stairs.route import contacts
    from src.tasks.locomotion.a2_visual.task import Task
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import LEG_CONTACT_FORCE
    from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_FRICTION

    widths = batch["widths"]
    initial = TaskState.from_flat(batch["initial"], widths)
    end = TaskState.from_flat(batch["targets"].flatten(0, 1), widths)
    for tensor in (initial.data, end.data, batch["actions"], batch["histories"], *batch["physics"].values()):
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite PD data")
    valid = batch["valid"]
    if not torch.equal(valid[:, 1:], (~batch["terminated"][:, :-1]).cumprod(1).bool()):
        raise ValueError("Invalid terminal mask")
    if (not torch.equal(Task.route(initial)[:, M.CLOCK].long(), batch["tick"])
            or not (initial.context[:, CONTEXT_FRICTION] == .6).all()
            or not torch.equal(Task.course(initial), batch["course"])
            or not torch.equal(Task.level(initial), batch["level"])):
        raise ValueError("Mismatch between physical and course initialization")
    _, _, layer, loaded, _ = contacts(end.physical, end.context[:, CONTEXT_ORIGIN], Task.route(end), .4)
    levels = layer.reshape(-1, HORIZON, 4)
    count = Task.route(initial)[:, M.COUNT]
    active = loaded.reshape(-1, HORIZON, 4) & valid[..., None]
    _, _, _, previous, _ = contacts(initial.physical, initial.context[:, CONTEXT_ORIGIN], Task.route(initial), .4)
    new = active & ~torch.cat((previous[:, None], active[:, :-1]), 1)
    stairs = (levels > 0) & (levels <= count[:, None, None])
    legs = (end.physical[:, LEG_CONTACT_FORCE].view(-1, HORIZON) >= 5.) & valid
    stats = {}
    for k in batch["clip"].unique().tolist():
        ids = batch["clip"] == k
        starts = batch["tick"][ids]
        for a, b in batch["holdout"][k]:
            if ((starts-WARM-1 <= b) & (starts+HORIZON >= a)).any():
                raise ValueError("E3 time block overlapped training data")
        i = int(ids.nonzero()[0])
        stats[k] = dict(course=int(batch["course"][i]), level=int(batch["level"][i]),
                        windows=int(ids.sum()), distinct_starts=int(starts.unique().numel()),
                        transitions=int(valid[ids].sum()), terminals=int(batch["terminated"][ids].sum()),
                        new_loads=new[ids].sum((0, 1)).tolist(), stair_loads=int((stairs & new)[ids].sum()),
                        leg_peak_ge_5n=int(legs[ids].sum()))
    return dict(windows=len(valid), transitions=int(valid.sum()), leg_peak_ge_5n=int(legs.sum()),
                leg_peak_lt_5n=int(valid.sum()-legs.sum()), parts=stats)


def join(args):
    path = args.out/"pd_windows.pt"
    if path.exists():
        raise FileExistsError(path)
    parts = [torch.load(args.out/f"part{i}.pt", weights_only=True, map_location="cpu", mmap=True)
             for i in range(PARTS)]
    if any(d["format"] != FORMAT or d["expert"] != str(args.bank.resolve()) or
           d["widths"] != parts[0]["widths"] or d["seed"] != args.seed+i for i, d in enumerate(parts)):
        raise ValueError("Inconsistent part metadata")
    fields = [k for k, v in parts[0].items() if torch.is_tensor(v)]
    batch = {k: torch.cat([d[k] for d in parts]) for k in fields}
    holdout = {k: v for d in parts for k, v in d["holdout"].items()}
    physics = {k: torch.cat([d["physics"][k] for d in parts]) for k in parts[0]["physics"]}
    batch.update(physics=physics, holdout=holdout, format=FORMAT, widths=parts[0]["widths"],
                 expert=parts[0]["expert"], source_bank=parts[0]["expert"], seed=args.seed)
    stats = coverage(batch)
    if set(stats["parts"]) != set(range(37)):
        raise ValueError("Incomplete PD coverage")
    manifest = dict(expert=batch["expert"], seed=args.seed, workers=PARTS, format=FORMAT, horizon=HORIZON,
                    warmup=WARM, holdout_50hz_inclusive=holdout, modes=["nominal", "noise_sd_0.10", "bias_sd_1.25"],
                    **stats)
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    tmp = path.with_suffix(".partial")
    torch.save(batch, tmp)
    tmp.rename(path)
    print("Saved", path, "windows", stats["windows"], "valid", stats["transitions"])


if __name__ == "__main__":
    cli()
