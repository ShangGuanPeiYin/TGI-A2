# Copyright (c) 2026-2027 zh
"""用外部 A2-mpc 的 MPC、WBC 闭环采集专家，物理过程无拼接或状态跳转。

在有 MPC 依赖的 Python 环境运行：
OPENBLAS_NUM_THREADS=1 python -B tools/a2_visual_experts.py --mpc ../../A2-mpc/mpc-wbc \
    --all --out logs/a2_visual_experts/20261229_1531_verified

单条采集时把 --all 换成 --rise .10 --run .30 --steps 2 --level 0 --course 3。
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np


DT = 0.002
SUBSTEPS = 10


def scene(rise, run, steps):
    """三种视角共用相同踏板。规划用的接触标号按行进方向排列。"""
    from a2_stairs.model import build_model
    from a2_stairs.terrain import StairModel, Surface

    length = steps * run
    ground = Surface(0, -6., length + 6., -2., 2., 0., .1)
    if not steps:
        return build_model(0, surfaces=(ground,)), None, None
    boards = tuple(Surface(i + 1, i * run, (i + 1) * run, -.4, .4,
                           (i + 1) * rise, .01) for i in range(steps))
    platform = Surface(steps + 1, length, length + 6., -.4, .4, steps * rise, .01)
    m = build_model(steps, surfaces=(ground, *boards, platform))
    approach = Surface(0, -6., 0., -2., 2., 0., .1)
    upstairs = StairModel((approach, *boards, platform), steps, run_m=run)
    # 下行足站在末级或顶台时属于同一支撑高度，零号为最高表面。
    levels = [Surface(0, length - run, length + 6., -.4, .4, steps * rise, .01)]
    for i in range(1, steps):
        b = boards[-1 - i]
        levels.append(Surface(i, b.xmin, b.xmax, b.ymin, b.ymax, b.z, b.thickness))
    levels.append(Surface(steps, -6., 0., -2., 2., 0., .1))
    return m, upstairs, StairModel(tuple(levels), steps, run_m=run)


def contact_forces(m, d, index):
    """实际受力与踏面承重分开统计，法向朝向脚底。"""
    load = np.zeros(4)
    forces = np.zeros((4, 3))
    edge = np.zeros(4)
    shank = np.zeros(4)
    wrench = np.empty(6)
    for j, pair in enumerate(d.contact):
        a, b = pair.geom
        mujoco.mj_contactForce(m, d, j, wrench)
        if a in index or b in index:
            foot, sign = (a, -1) if a in index else (b, 1)
            i = index[foot]
            forces[i] += sign * (wrench[:3] @ pair.frame.reshape(3, 3))
            if sign * pair.frame[2] > .95:
                load[i] += wrench[0]
            else:
                edge[i] += wrench[0]
        else:
            other = b if m.geom_bodyid[a] == 0 else a
            leg = m.body(m.geom_bodyid[other]).name[:2]
            if leg not in ("FL", "FR", "RL", "RR"):
                raise RuntimeError(f"non-leg collision at {d.time}")
            shank[("FL", "FR", "RL", "RR").index(leg)] += wrench[0]
    return load, forces, edge, shank


class Expert:
    """单一物理实例和电机队列，转换控制模式时保持实际状态。"""

    def __init__(self, rise, run, steps, course):
        from a2_stairs.adaptive import speed_limits
        from a2_stairs.control import WholeBodyController
        from a2_stairs.flat import HOME
        from a2_stairs.latency import Timing, Feedback, TorquePreview
        from a2_stairs.model import initialize, build_model, LEGS
        from a2_stairs.motor import MotorResponse

        self.model, self.up, self.down = scene(rise, run, steps)
        self.plant = d = mujoco.MjData(self.model)
        self.robot = build_model(0, robot_only=True)
        self.state = mujoco.MjData(self.robot)
        self.wbc = WholeBodyController(self.robot, "mujoco")
        self.limits = speed_limits(self.robot)
        self.index = {self.model.geom(leg + "_foot_collision").id: i for i, leg in enumerate(LEGS)}
        self.motor = MotorResponse(12, DT, 4, 5)
        self.feedback = Feedback(1)
        self.predictor = TorquePreview(Timing("stress", 4, 5, 2, 0, True, 6, 5),
                                       DT, self.robot.actuator_ctrlrange[:, 1])
        self.height, self.edge = steps * rise, (steps - 1) * run
        self.log = []
        self.events = []
        height = self.height if course == 2 else 0.
        x = self.edge + .44 if course == 2 else 0. if course == 0 else -1.
        offsets = HOME if course in (2, 0) else np.sign(HOME) * [.25944, .202903]
        self.feet = np.column_stack((offsets + [x, 0.], np.full(4, height + .032)))
        self.base = np.array([x, 0., height + (.45 if course == 0 else .43)])
        initialize(self.model, d, self.base, np.eye(3), self.feet)

    def _read(self):
        d, s = self.plant, self.state
        self.obs = contact_forces(self.model, d, self.index)
        self.meas = self.feedback.sample(d.qpos, d.qvel, self.obs[0])
        s.qpos[:], s.qvel[:], self.predicted = self.predictor.predict(self.model, self.meas)
        s.time = d.time
        mujoco.mj_forward(self.robot, s)
        return s.site_xpos[self.wbc.sites]

    def _act(self, ref, mpc, vx):
        m, d, wbc = self.model, self.plant, self.wbc
        wbc.mu = mpc.mu
        forces = mpc.compute(self.state, ref)
        tau = wbc.compute(self.state, ref.feet, ref.foot_vel, ref.foot_acc, ref.base_pos,
                          ref.base_rot, ref.base_vel, ref.stance, forces,
                          loading=ref.loading, base_acc=ref.base_acc)
        u = self.predictor.command(tau)
        d.ctrl[:] = self.motor.step(u)
        self.log.append((d.qpos.copy(), d.qvel.copy(), d.geom_xpos[list(self.index)],
                         *self.obs, [vx, 0., 0.], d.ctrl.copy(), float(d.time), u.copy(),
                         ref.stance.copy(), ref.feet.copy()))
        mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or d.qpos[2] < .15 or abs(d.qpos[1]) > .18:
            raise RuntimeError(f"unstable plant at {d.time}")

    def _mark(self, name):
        self.events.append((name, len(self.log)))
        print(f"{name} t={self.plant.time:.3f} xyz={self.plant.qpos[:3]}", flush=True)

    def walk(self, destination, floor, phase):
        from a2_stairs.auto_down import LevelMove
        from a2_stairs.mpc import ForceMPC

        self._mark(phase)
        self.wbc.joint_speeds = None
        plan = LevelMove.straight(self.base[:2], 0., floor, destination - self.base[0],
                                  initial_feet=self.feet, initial_z=self.base[2])
        mpc = ForceMPC(self.robot)
        for k in range(plan.duration):
            self._read()
            r = plan.reference(k * DT, mpc)
            self._act(r, mpc, r.base_vel[0])
        self.base, self.feet = r.base_pos, plan.feet[-1].copy()
        self._settled(destination)

    def _settled(self, x):
        tail = self.log[-250:]
        if abs(self.plant.qpos[0] - x) > .06 or max(abs(row[1][0]) for row in tail) > .05:
            raise RuntimeError(f"did not settle at {x:.3f} m")

    def ascend(self, speed, stop):
        from a2_stairs.adaptive import AdaptivePlanner
        from a2_stairs.gait_reference import load_reference, DEFAULT_REFERENCE
        from a2_stairs.mpc import PreviewMPC

        self._mark("ascend")
        self.wbc.joint_speeds = self.limits
        mpc = PreviewMPC(self.robot, mu=.32, horizon=20)
        model, _, _ = scene(self.up.surfaces[1].z, self.up.run_m, self.up.steps)
        plan = AdaptivePlanner(self.up, self.feet, self.base, model=model, speed=speed, gait="auto",
                               prior=load_reference(DEFAULT_REFERENCE, speed), horizon=mpc.horizon)
        stand = 0
        for _ in range(plan.stop + 8000):
            feet = self._read()
            support = self.up.associate_contacts(feet, (self.predicted >= 1) & (self.meas[2] >= 1))
            r = plan.update(self.plant.time, feet, self.state.qpos[:3], support, self.predicted)
            self._act(r, mpc, 0. if r.done else speed)
            if r.done:
                stand += 1
                if stop and stand < 500:
                    continue
                if stop:
                    self._settled(r.base_pos[0])
                self.base, self.feet = r.base_pos.copy(), r.feet.copy()
                if np.min(self.plant.geom_xpos[list(self.index), 0]) <= self.edge + .032:
                    raise RuntimeError("incomplete ascent")
                return
        raise RuntimeError("ascent timeout")

    def descend(self):
        from a2_stairs.auto_down import Flight
        from a2_stairs.descent import body
        from a2_stairs.mpc import PreviewMPC

        self._mark("descend")
        self.wbc.joint_speeds = self.limits
        mpc = PreviewMPC(self.robot, mu=.32, horizon=12)
        flight = Flight(np.r_[self.base, 0., 0., 0.], self.feet)
        for k in range((self.down.steps + 5) * 1600):
            feet = self._read()
            r, done = flight.tick(self.down, self.down.steps, k, feet, self.meas[2], mpc.horizon)
            self._act(r, mpc, 0. if flight.stand and flight.n == self.down.steps + 2 else -.22)
            if done:
                self.base = body(flight.goal)[:3]
                self.feet = flight.goal
                return
        raise RuntimeError("descent timeout")


def capture(args, path):
    expert = Expert(args.rise, args.run, args.steps, args.course)
    try:
        if args.course == 0:
            expert.walk(1.08, 0., "forward")
            expert.walk(-.14, 0., "backward")
        if args.course in (1, 3):
            expert.ascend(args.speed, args.course == 1)
        if args.course == 3:
            expert.walk(expert.edge + 3.42, expert.height, "platform")
            expert.walk(expert.edge + .44, expert.height, "return")
        if args.course in (2, 3):
            expert.descend()
            expert.walk(-3.40, 0., "exit")
        expert._mark("finished")
    except (RuntimeError, ValueError) as exc:
        expert._mark("failed")
        (path / "failure.txt").write_text(str(exc))
        raise
    finally:
        if expert.log:
            keys = ("qpos", "qvel", "feet", "load", "force", "edge", "leg", "command",
                    "torque", "time", "sent", "stance", "planned_feet")
            data = {name: np.asarray(column) for name, column in zip(keys, zip(*expert.log))}
            np.savez_compressed(path / "raw.npz", **data)
            (path / "events.json").write_text(json.dumps(expert.events))
    if data["leg"].max() > 5:
        raise RuntimeError("leg collision")
    bank = path.parent / "bank"
    bank.mkdir(exist_ok=True)
    # 验证通过的轨迹才可见。诊断失败时保留原始数据和候选帧，避免混入训练集。
    from tools.a2_visual_audit import inspect

    candidate = path / (path.name + ".npz")
    export(data, args, candidate)
    summary = inspect(candidate)
    (path / "audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    candidate.rename(bank / candidate.name)


def export(data, args, outfile):
    """状态及受力均为发令前观测，峰值按半开时间窗 [t, t+20 ms) 统计，仅用于专家诊断。"""
    count = len(data["time"]) // SUBSTEPS
    idx = slice(0, count * SUBSTEPS, SUBSTEPS)

    def group(key):
        return data[key][:count * SUBSTEPS].reshape(count, SUBSTEPS, 4)

    out = {key: data[key][idx].astype(np.float32) for key in ("qpos", "qvel", "feet", "command")}
    np.savez_compressed(outfile, **out, course=args.course, level=args.level, dt=DT * SUBSTEPS,
                         geometry=[args.rise, args.run, args.steps], time=data["time"][idx],
                         contact=data["load"][idx] >= 6., support_peak=group("load").max(1),
                         edge_peak=group("edge").max(1), leg_peak=group("leg").max(1),
                         impulse=DT * group("load").sum(1))


def requests(args, parser):
    """按课程表为每档选一条确定几何。几何改变必须重新生成匹配的参考。"""
    from src.tasks.locomotion.a2_visual.course import LEVELS

    geometry = (args.level, args.rise, args.run, args.steps)
    if args.all:
        if any(v is not None for v in geometry):
            parser.error("--all supplies the levels and dimensions")
        yield 0, 0, 0., 0., 0
        counts = (2, 2, 3, 3, 3, 3, 3, 3, 8, 20, 24, 40)
        for level, ((rise, run, lo, hi), count) in enumerate(zip(LEVELS, counts, strict=True)):
            if not lo <= count <= hi:
                parser.error(f"Invalid automatic stair count for level {level}")
            for course in (1, 2, 3):
                yield course, level, rise, run, count
        return
    if any(v is None for v in geometry):
        parser.error("Single clip needs --level, --rise, --run and --steps")
    if args.course:
        rise, run, lo, hi = LEVELS[args.level]
        if (args.rise, args.run) != (rise, run) or not lo <= args.steps <= hi:
            parser.error("Geometry does not match training level")
    elif any(geometry):
        parser.error("Flat course requires zero level, rise, run and count")
    yield args.course, *geometry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mpc", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--course", type=int, choices=range(4))
    p.add_argument("--level", type=int, choices=range(12))
    p.add_argument("--rise", type=float)
    p.add_argument("--run", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--speed", type=float, default=.25)
    args = p.parse_args()
    if not (args.mpc / "a2_stairs/model.py").is_file():
        p.error("Missing A2-mpc checkout")
    if not np.isfinite(args.speed) or args.speed <= 0:
        p.error("Invalid ascent speed")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(args.mpc.resolve()))
    rev = subprocess.check_output(["git", "-C", str(args.mpc), "rev-parse", "HEAD"], text=True).strip()
    for course, level, rise, run, steps in requests(args, p):
        path = args.out / f"course{course}_L{level:02}"
        path.mkdir(parents=True, exist_ok=False)
        clip = argparse.Namespace(mpc=args.mpc, out=args.out, course=course, level=level, rise=rise,
                                  run=run, steps=steps, speed=args.speed)
        (path / "config.json").write_text(json.dumps({**vars(clip), "revision": rev,
            "mujoco": mujoco.__version__, "dt": DT, "delay_ms": 4, "motor_tau_ms": 5,
            "state_source": "simulator", "terrain_source": "scene_geometry"}, default=str, indent=2))
        capture(clip, path)


if __name__ == "__main__":
    main()
