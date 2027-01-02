# Copyright (c) 2026-2027 zh
"""根据实际承重重建局部落足预览。通过独立 CPU 进程调用上游 MPC 与 WBC。"""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


PERIOD = .02
REJOIN = 5
PREVIEW = 18


def bridge(raw, tick, q, v, feet, loaded, anchor, contact, geometry):
    """衔接回原始任务的第 5 拍。不能在未承重时假设已经换到下一层。"""
    from .tracker_windows import foot_levels

    if loaded.sum() < 2 or (loaded & ~contact).any():
        return None
    if (tick+REJOIN)*10 >= len(raw["qpos"]):
        return None
    times = ((tick+np.arange(PREVIEW))*10).clip(max=len(raw["qpos"])-1)
    qref, vref, plan = (raw[k][times].copy() for k in ("qpos", "qvel", "feet"))
    support = raw["load"][times] >= 6.
    support[0] = loaded
    height = geometry[0]
    actual_level = foot_levels(feet, geometry)
    expected = foot_levels(plan, geometry)
    if (np.abs(feet[loaded, 2]-.032-height*actual_level[loaded]) > .025).any():
        return None
    # 用同一支撑期的实际锚点；来态与记录明显不符时不尝试跨落足期纠偏。
    if (np.linalg.norm(feet[loaded]-anchor[loaded], axis=1) > .035).any():
        return None
    terrain = np.where(loaded, actual_level, foot_levels(anchor, geometry))
    plan[0] = feet
    for j in range(4):
        if loaded[j]:
            # 已建立支撑的落脚保持原锚点直到下一次抬脚，不能滑到参考落点。
            ends = np.flatnonzero(~support[1:, j])+1
            end = int(ends[0]) if len(ends) else len(plan)
            if end > REJOIN and np.linalg.norm(feet[j]-plan[REJOIN, j]) > .025:
                return None
            plan[1:end, j] = anchor[j]
        else:
            # 脚在空中时从真实高度接入。预估最早可达拍，禁止隔空提前承重。
            landings = np.flatnonzero(support[1:, j])+1
            if not len(landings):
                continue
            start = int(landings[0])
            distance = np.linalg.norm(feet[j]-plan[start, j])
            landing = max(start, int(np.ceil(distance/.040)))
            if landing >= len(plan) or not support[landing, j]:
                return None
            support[:landing, j] = False
            u = np.arange(1, landing)[:, None]/landing
            path = (1-u)*feet[j]+u*plan[landing, j]
            path[:, 2] = np.maximum(path[:, 2], plan[1:landing, j, 2])
            plan[1:landing, j] = path
    # 可达性修正不能让应在回接拍承重的脚仍悬空，否则落点和 MPC 支撑计划会冲突。
    if (support.sum(1) < 2).any() or not np.array_equal(support[REJOIN], raw["load"][times[REJOIN]] >= 6.):
        return None
    # 同一拍先核对旧支撑，再登记新踏面；禁止前足抢在两只后足之前下阶。
    for k in range(1, PREVIEW):
        touch = support[k] & ~support[k-1]
        step = expected[k]-terrain
        if (np.abs(step[touch]) > 1).any():
            return None
        if (touch[:2] & (step[:2] < 0) & (expected[k, :2] < terrain[2:].min())).any():
            return None
        terrain[touch] = expected[k, touch]
        if (support[k] & (foot_levels(plan[k], geometry) != terrain)).any():
            return None
    # 对实际姿态偏差做有限时长的平滑收敛。终点严格恢复原始运动参考。
    u = np.minimum(np.arange(PREVIEW)/REJOIN, 1.)[:, None]
    blend = 1-u**2*(3-2*u)
    qref += blend*(q-qref[0])
    qref[:, 3:7] /= np.linalg.norm(qref[:, 3:7], axis=1, keepdims=True)
    vref += blend*(v-vref[0])
    plan[REJOIN] = raw["feet"][times[REJOIN]]
    return qref, vref, plan, support


class Planner:
    """保持求解器运行环境与上游一致。进程异常、接口错误和数值错误显式上报。"""

    def __init__(self, mpc):
        self.path = Path(mpc).resolve()
        self.process = None

    def check_worker(self):
        if self.process is None:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            python = env.get("A2_MPC_PYTHON", sys.executable)
            self.process = subprocess.Popen([python, "-u", __file__, str(self.path)], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, text=True, env=env)
            ready = self.process.stdout.readline()
            if not ready:
                self.close()
                raise RuntimeError("Cannot start MPC solver. Check A2_MPC_PYTHON, quadprog and osqp.")
            self.metadata = json.loads(ready)
        return self.metadata

    def solve(self, plan, queue):
        self.check_worker()
        line = json.dumps([a.tolist() for a in (*plan, queue)], allow_nan=False)
        self.process.stdin.write(line+"\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("MPC worker exited. Check A2_MPC_PYTHON and solver dependencies.")
        result = json.loads(response)
        if "infeasible" in result:
            return None
        torque = np.asarray(result["torque"])
        if torque.shape != (REJOIN, 12) or not np.isfinite(torque).all():
            raise ValueError("Invalid MPC/WBC output")
        return torque

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.stdout.close()
            self.process.wait()
            self.process = None


def torques(robot, q, v, feet, support, queue):
    """离散步长 20 ms 的重规划。上游力 MPC 按实际支撑重新分配，WBC 逆动力学求关节力矩。"""
    import mujoco
    from a2_stairs.control import WholeBodyController
    from a2_stairs.mpc import ForceMPC

    d = mujoco.MjData(robot)
    mpc = ForceMPC(robot, mu=.32)
    wbc = WholeBodyController(robot, "mujoco", mu=mpc.mu)
    wbc.last_raw_tau[:] = queue[1]
    velocity = np.gradient(feet, PERIOD, axis=0)
    acceleration = np.gradient(velocity, PERIOD, axis=0).clip(-45., 45.)
    velocity[support] = 0.
    acceleration[support] = 0.
    rotations = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
    output = []
    for k in range(REJOIN):
        d.qpos[:], d.qvel[:], d.time = q[k], v[k], k*PERIOD
        mujoco.mj_forward(robot, d)
        idx = k+np.arange(mpc.horizon)*round(mpc.dt/PERIOD)
        base_vel = np.r_[v[k, :3], rotations[k]@v[k, 3:6]]
        ref = SimpleNamespace(base_pos=q[k, :3], base_rot=rotations[k], base_vel=base_vel,
                              stance=support[k], preview_feet=feet[idx], preview_stance=support[idx])
        force = mpc.compute(d, ref)
        tau = wbc.compute(d, feet[k], velocity[k], acceleration[k], ref.base_pos, ref.base_rot, base_vel,
                          support[k], force, base_acc=((v[k+1, :3]-v[k, :3])/PERIOD).clip(-6., 6.))
        output.append(tau)
    return np.asarray(output)


def serve(path):
    import mujoco

    sys.path.insert(0, str(path))
    from a2_stairs import model

    if Path(model.__file__).resolve() != path/"a2_stairs/model.py":
        raise RuntimeError("Unexpected MPC source")
    from a2_stairs.control import WholeBodyController
    from a2_stairs.mpc import ForceMPC
    from importlib.metadata import version

    robot = model.build_model(0, robot_only=True)
    # 上游动力学调用使用旧版 mj_fullM 签名，仅检查构造器不能排除 ABI 差异。
    example = mujoco.MjData(robot)
    mujoco.mj_forward(robot, example)
    mujoco.mj_fullM(robot, np.empty((robot.nv, robot.nv)), example.qM)
    WholeBodyController(robot, "mujoco")
    ForceMPC(robot, mu=.32)
    packages = {k: version(k) for k in ("mujoco", "numpy", "scipy", "quadprog", "osqp")}
    print(json.dumps(dict(python=sys.executable, solver=str(path), packages=packages)), flush=True)
    for line in sys.stdin:
        try:
            output = torques(robot, *map(np.asarray, json.loads(line)))
        except RuntimeError as exc:
            if not str(exc).startswith(("force MPC:", "WBC infeasible:")):
                raise
            result = dict(infeasible=str(exc))
        else:
            result = dict(torque=output.tolist())
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())
