# Copyright (c) 2026-2027 zh
"""固定规划下用 MPC 同规格动力学重解 50 Hz 关节目标，标签必须经过实际物理检查。"""

import json
from pathlib import Path
import sys

import mujoco
import numpy as np


DT = .002
SUBSTEPS = 10
DEFAULT = np.tile([-.1, .9, -1.8, .1, .9, -1.8], 2)
KP = np.tile([100., 100., 150.], 4)
KD = np.tile([4., 4., 6.], 4)
ALPHA = -np.expm1(-DT/.005)
SCALE = .25
PERIOD = DT*SUBSTEPS


def targets(raw):
    """发令前瞬时状态与发送的需求力矩对齐，最后一拍必须具有完整的下一状态。"""
    n = (len(raw["time"])-1)//SUBSTEPS
    if n < 2 or not np.allclose(raw["time"], np.arange(len(raw["time"]))*DT, atol=1e-7, rtol=0.):
        raise ValueError("Expected a continuous MPC clock starting at t=0")
    end = n*SUBSTEPS
    q = raw["qpos"][:end, 7:]
    v = raw["qvel"][:end, 6:]
    return (q + (raw["sent"][:end]+KD*v)/KP).reshape(n, SUBSTEPS, 12).mean(1)


class Servo:
    """用真实动力学进行两拍有限差分射击，既有上游参考只作为目标和初值。"""

    def __init__(self, model):
        self.model = m = model
        self.ids = [m.geom(leg+"_foot_collision").id for leg in ("FL", "FR", "RL", "RR")]
        self.index = {geom: i for i, geom in enumerate(self.ids)}
        self.limit = m.actuator_ctrlrange[:, 1]
        self.trial = mujoco.MjData(m)
        self.perturb = np.eye(12)*.002
        if m.opt.timestep != DT or not np.array_equal(self.limit, KP*1.2):
            raise ValueError("Inconsistent physical control parameters")

    def apply(self, state, queue, target, *, measure=False):
        """顺序执行传输延迟、电机滤波和物理步。测量标签覆盖 (t,t+20 ms]。"""
        first, second, output = queue
        if measure:
            loads, edge, leg, saturation = [], 0., 0., 0
        for _ in range(SUBSTEPS):
            demand = KP*(target-state.qpos[7:])-KD*state.qvel[6:]
            output = output+ALPHA*(first-output)
            first, second = second, np.clip(demand, -self.limit, self.limit)
            state.ctrl[:] = output
            mujoco.mj_step(self.model, state)
            if measure:
                mujoco.mj_forward(self.model, state)
                load, side, limb = contact_loads(self.model, state, self.index)
                loads.append(load)
                edge, leg = max(edge, side), max(leg, limb)
                saturation += int((np.abs(demand) > self.limit).sum())
        motors = np.stack((first, second, output))
        if not measure:
            return motors
        return motors, np.stack(loads), edge, leg, saturation

    def solve(self, state, queue, initial, goal):
        """最小化两拍末的机身与足端漂移，正则约束本拍关节目标和下一拍速度。"""
        q, v, feet = goal
        trial = self.trial
        seed = initial[0]

        def residual(x):
            trial.qpos[:] = state.qpos
            trial.qvel[:] = state.qvel
            trial.qacc_warmstart[:] = state.qacc_warmstart
            trial.time = state.time
            motors = self.apply(trial, queue, x)
            for future in initial[1:]:
                motors = self.apply(trial, motors, future)
            mujoco.mj_forward(self.model, trial)
            dq, dv = trial.qpos-q, trial.qvel-v
            foot_error = (trial.geom_xpos[self.ids]-feet).flatten()
            # 平移、姿态、速度、角速度、关节和落足误差按量纲缩放。
            return np.concatenate((dq[:3]/.001, dq[4:7]/.005, (dv[:3]+5*dq[:3])/.016,
                                   (dv[3:6]+10*dq[4:7])/.1, dq[7:]/.025, dv[6:]/.8,
                                   foot_error/.003, (x-seed)/.04))

        baseline = residual(seed)
        jac = np.stack([residual(seed+d)-baseline for d in self.perturb], 1)/.002
        delta = np.linalg.solve(jac.T@jac, -jac.T@baseline).clip(-.1, .1)
        for scale in (1., .3):
            x = seed+scale*delta
            r = residual(x)
            if r@r < baseline@baseline:
                return x
        return seed.copy()


def goal_at(raw, end):
    return tuple(raw[k][end*SUBSTEPS] for k in ("qpos", "qvel", "feet"))


def check(state, foot, goal, edge, leg, saturation):
    desired, _, feet = goal
    root = np.linalg.norm(state.qpos[:3]-desired[:3])
    joint = np.max(np.abs(state.qpos[7:]-desired[7:]))
    endpoint = np.max(np.linalg.norm(foot-feet, axis=-1))
    valid = (root < .025 and joint < .12 and endpoint < .025
             and edge < 5. and leg < 5. and saturation == 0)
    return valid, root, joint, endpoint


def contact_loads(model, state, index):
    """保留实测垂向支撑、边缘碰撞和非足接触，机身接触一律作废。"""
    load, side, leg = np.zeros((3, 4))
    wrench = np.empty(6)
    for i, contact in enumerate(state.contact):
        a, b = contact.geom
        mujoco.mj_contactForce(model, state, i, wrench)
        if a in index or b in index:
            foot, sign = (a, -1.) if a in index else (b, 1.)
            (load if sign*contact.frame[2] > .95 else side)[index[foot]] += wrench[0]
        else:
            other = b if model.geom_bodyid[a] == 0 else a
            prefix = model.body(model.geom_bodyid[other]).name[:2]
            if prefix not in ("FL", "FR", "RL", "RR"):
                return load, side.max(), np.inf
            leg[("FL", "FR", "RL", "RR").index(prefix)] += wrench[0]
    return load, side.max(), leg.max()


def build_plant(mpc, cfg):
    """只加载上游物理构造，不导入规划求解器。使用与采集同规格的碰撞盒。"""
    path = Path(mpc).resolve()
    if not (path/"a2_stairs/model.py").is_file():
        raise ValueError("Missing MPC model repository")
    sys.path.insert(0, str(path))
    try:
        from a2_stairs import model
        from a2_stairs.terrain import Surface
    finally:
        sys.path.pop(0)
    if Path(model.__file__).resolve() != path/"a2_stairs/model.py":
        raise ValueError("Already loaded a different A2 MPC implementation")
    height, tread, count = cfg["rise"], cfg["run"], cfg["steps"]
    end = count*tread
    boxes = [Surface(0, -6., end+6., -2., 2., 0., .1)]
    for i in range(count):
        boxes.append(Surface(i+1, i*tread, (i+1)*tread, -.4, .4, (i+1)*height, .01))
    if count:
        boxes.append(Surface(count+1, end, end+6., -.4, .4, count*height, .01))
    return model.build_model(count, surfaces=tuple(boxes))


def supports(load, start, observed):
    """逐足验证当前态或一个策略周期。仅在换足边界容许提前或延后 10 ms。"""
    ticks = start+np.arange(len(observed))
    nearby = (ticks[:, None]+np.arange(-5, 6)).clip(0, len(load)-1)
    planned = load[ticks] >= 6.
    possible = ((load[nearby] >= 6.) == observed[:, None, :]).any(1)
    # 即使两端都有短暂换相，也不能把某只脚整段持续承重替换为腾空，反之亦然。
    return bool(possible.all() and ((planned != observed).sum(0) <= 5).all())


class Relabeler:
    """仅在已有规划的局部支撑序列仍可实现时纠偏，不重规划失去支撑的任意来态。"""

    def __init__(self, data, mpc):
        self.data, self.mpc = data, mpc
        self.training = set(data.clip[data.split == 0].unique().tolist())
        self.models, self.references = {}, {}

    def _load(self, clip):
        if clip not in self.references:
            source = Path(self.data.sources[clip])
            cfg = json.loads((source/"config.json").read_text())
            key = (cfg["rise"], cfg["run"], cfg["steps"])
            if not np.allclose(key, self.data.bank.geometry[clip].cpu().numpy()):
                raise ValueError("Expert geometry changed")
            if key not in self.models:
                self.models[key] = Servo(build_plant(self.mpc, cfg))
            with np.load(source/"raw.npz", allow_pickle=False) as archive:
                raw = {k: archive[k] for k in ("time", "qpos", "qvel", "feet", "sent", "load")}
            nominal = targets(raw)
            n = len(nominal)
            if (n != int(self.data.bank.lengths[clip])
                    or not np.array_equal(raw["qpos"][:n*SUBSTEPS:SUBSTEPS].astype(np.float32),
                                          self.data.bank.qpos[clip, :n].cpu().numpy())):
                raise ValueError("Motion reference changed")
            self.references[clip] = self.models[key], raw, nominal
        return self.references[clip]

    def __call__(self, clip, tick, qpos, qvel, motor, loaded):
        if clip not in self.training:
            raise ValueError("Relabeling a held-out route is forbidden")
        if (qpos.shape != (19,) or qvel.shape != (18,) or motor.shape != (36,)
                or loaded.shape != (4,) or loaded.dtype != np.bool_
                or not np.isfinite(np.concatenate((qpos, qvel, motor))).all()):
            raise ValueError("Expected finite pose, velocity, motor queue and measured foot supports")
        servo, raw, nominal = self._load(clip)
        if tick < 0 or tick >= len(nominal):
            return None
        goal, _, _ = goal_at(raw, tick)
        if (np.linalg.norm(qpos[:3]-goal[:3]) > .025 or np.max(np.abs(qpos[7:]-goal[7:])) > .12
                or np.abs(qpos[3:7]@goal[3:7]) < .998):
            return None
        if not supports(raw["load"], tick*SUBSTEPS, loaded[None]):
            return None
        actual = mujoco.MjData(servo.model)
        actual.qpos[:], actual.qvel[:] = qpos, qvel
        if qpos[3:7]@goal[3:7] < 0.:
            actual.qpos[3:7] *= -1.
        actual.time = tick*PERIOD
        queue = np.asarray(motor, dtype=np.float64).reshape(3, 12)
        actual.ctrl[:] = queue[2]
        mujoco.mj_forward(servo.model, actual)
        stop = min(tick+2, len(nominal))
        target = servo.solve(actual, queue, nominal[tick:stop], goal_at(raw, stop))
        action = ((target-DEFAULT)/SCALE).astype(np.float32)
        # 用当前实际状态和队列重新执行候选，若不满足原落脚支撑时序则拒绝。
        for i in range(tick, stop):
            target = DEFAULT+SCALE*action if i == tick else nominal[i]
            queue, loads, edge, leg, sat = servo.apply(actual, queue, target, measure=True)
            feet = actual.geom_xpos[servo.ids]
            ok, *_ = check(actual, feet, goal_at(raw, i+1), edge, leg, sat)
            if not ok or not supports(raw["load"], i*SUBSTEPS+1, loads >= 6.):
                return None
        return action
