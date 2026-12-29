# Copyright (c) 2026-2027 zh
"""复查专家时钟与接触，比较触地前快照的原力矩重放和 50 Hz 位置伺服局部可达性。

示例（使用 MPC 环境）：
python -B tools/a2_visual_pd_check.py --mpc ../../A2-mpc/mpc-wbc \
  --input logs/a2_visual_experts/20261229_1520_batch/course3_L07 \
  --out logs/a2_visual_verify/20261229_1522/L07
"""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from a2_visual_experts import DT, SUBSTEPS, contact_forces, scene


# 与 src/assets/robots/a2/a2_robot.py 的 A2 默认值对齐。专家 Python 不依赖 mjlab。
KP = np.tile([100., 100., 150.], 4)
KD = np.tile([4., 4., 6.], 4)
DEFAULT = np.tile([-.1, .9, -1.8, .1, .9, -1.8], 2)


def events(log, cfg, phases):
    """在相应方向的落脚事件中选首个前、后足、中段和末次落脚。"""
    result = {}
    for direction in ("ascend", "descend"):
        if direction not in phases:
            continue
        start = phases[direction]
        stop = min(v for v in phases.values() if v > start)
        z = log["feet"][start:stop, :, 2] - .032
        level = np.rint(z / cfg["rise"])
        lo = 0 if direction == "descend" else 1
        targets = np.arange(lo, lo + cfg["steps"])
        hit = (log["load"][start:stop] >= 6.) & (abs(z - level * cfg["rise"]) < .03)
        # 同一脚在同一级短暂失载后再次受力不能算新的落阶事件。
        ticks = np.arange(stop - start)[:, None]
        first = np.stack([np.where(hit & (level == k), ticks, stop-start).min(0) for k in targets])
        if (first == stop-start).any():
            raise ValueError(f"Missing tread contact during {direction}")
        order = np.argsort(first.ravel())
        idx, leg = first.ravel()[order], order % 4
        for group, mask in (("front", leg < 2), ("rear", leg >= 2)):
            i = np.flatnonzero(mask)
            if len(i) < 1:
                raise ValueError(f"Missing {group} touchdown during {direction}")
            for key, j in (("first", i[0]), ("middle", i[len(i)//2]), ("last", i[-1])):
                entry = (int(idx[j]) + start, int(leg[j]))
                if entry not in result.values():
                    result[f"{direction}_{group}_{key}"] = entry
    return result


def check_window(model, log, feet, k, leg, mode):
    """使用实际发过的目标力矩和电机状态。快照之后不重置，不向 PD 注入专家力矩。"""
    from a2_stairs.motor import MotorResponse

    start = (k // SUBSTEPS - 5) * SUBSTEPS
    end = start + 10 * SUBSTEPS
    if start < 2 or end >= len(log["qpos"]):
        raise ValueError("Insufficient history around touchdown")
    d = mujoco.MjData(model)
    d.qpos[:] = log["qpos"][start]
    d.qvel[:] = log["qvel"][start]
    d.time = log["time"][start]
    mujoco.mj_forward(model, d)
    servo = MotorResponse(12, DT, 4, 5)
    servo.queue.extend(log["sent"][start-2:start])
    servo.output = log["torque"][start-1].copy()
    limit = model.actuator_ctrlrange[:, 1]
    lo, hi = model.jnt_range[1:].T
    saturated = 0
    touched = None
    traces = []
    peak_leg = 0.
    target_range = 0.
    for j in range(start, end):
        if mode == "replay":
            demand = log["sent"][j]
        else:
            if j % SUBSTEPS == 0:
                # 每拍以 10 个子步的最小二乘力矩等效位置作离线目标。
                # 目标使用未来参考，仅用于检查局部运动能力，不能作为在线策略观测。
                block = slice(j, j + SUBSTEPS)
                target = (log["qpos"][block, 7:] +
                          (log["sent"][block] + KD * log["qvel"][block, 6:]) / KP).mean(0)
                action = (target - DEFAULT) / .25
                target_range = max(target_range, float(np.abs(action).max()))
                target = DEFAULT + .25 * action
                if mode == "joint_limited_pd":
                    target = np.clip(target, lo, hi)
            demand = KP * (target - d.qpos[7:]) - KD * d.qvel[6:]
            saturated += int((abs(demand) > limit).sum())
        d.ctrl[:] = servo.step(demand.clip(-limit, limit))
        mujoco.mj_step(model, d)
        mujoco.mj_forward(model, d)
        load, _, _, limb = contact_forces(model, d, feet)
        if touched is None and load[leg] >= 6.:
            touched = j + 1
        peak_leg = max(peak_leg, float(limb.max()))
        feet_err = d.geom_xpos[list(feet)] - log["feet"][j + 1]
        traces.append((np.linalg.norm(d.qpos[:3] - log["qpos"][j+1, :3]),
                       np.linalg.norm(feet_err, axis=1).max(),
                       abs(d.qpos[7:] - log["qpos"][j+1, 7:]).max()))
    x, f, q = np.max(traces, axis=0)
    return dict(root_max_m=x, foot_max_m=f, joint_max_rad=q, peak_leg_n=peak_leg,
                saturated_fraction=saturated / ((end-start)*12), max_abs_action=target_range,
                touchdown_error_s=None if touched is None else (touched-k)*DT)


def check(directory):
    from a2_stairs.model import LEGS
    cfg = json.loads((directory / "config.json").read_text())
    phases = dict(json.loads((directory / "events.json").read_text()))
    if "finished" not in phases:
        raise ValueError("Incomplete source trajectory")
    with np.load(directory / "raw.npz", allow_pickle=False) as src:
        log = dict(src)
    model, _, _ = scene(cfg["rise"], cfg["run"], cfg["steps"])
    feet = {model.geom(leg + "_foot_collision").id: i for i, leg in enumerate(LEGS)}
    if not np.allclose(np.diff(log["time"]), DT):
        raise ValueError("Discontinuous reference clock")
    increments = np.diff(log["qpos"][:, 7:], axis=0)
    defect = abs(increments - DT * log["qvel"][1:, 6:]).max()
    d = mujoco.MjData(model)
    residual = 0.
    for k in range(0, len(log["time"]), SUBSTEPS):
        d.qpos[:] = log["qpos"][k]
        mujoco.mj_fwdPosition(model, d)
        residual = max(residual, float(abs(d.geom_xpos[list(feet)] - log["feet"][k]).max()))
    if defect > 1e-7 or residual > 1e-7:
        raise ValueError("Kinematic mismatch in expert samples")
    targets = events(log, cfg, phases)
    reports = {}
    for key, (k, leg) in targets.items():
        reports[key] = dict(time_s=log["time"][k], leg=LEGS[leg])
        for mode in ("replay", "pd", "joint_limited_pd"):
            reports[key][mode] = check_window(model, log, feet, k, leg, mode)
        replay = reports[key]["replay"]
        if replay["foot_max_m"] > 1e-6 or replay["touchdown_error_s"] != 0.:
            raise ValueError(f"Incorrect torque replay in {key}")
    return dict(source=str(directory), joint_increment_max=defect, fk_error_max_m=residual,
                kp=KP.tolist(), kd=KD.tolist(), period_s=DT*SUBSTEPS, snapshot_s=.2,
                timing="2 ms event rounded down to a 20 ms boundary minus 100 ms",
                windows=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    sys.path.insert(0, str(args.mpc.resolve()))
    report = check(args.input)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
