# Copyright (c) 2026-2027 zh
"""从相同实际状态和电机队列检验候选，所有候选共享相同的速度扰动。"""

from dataclasses import dataclass

import mujoco
import numpy as np

from .tracker_windows import foot_levels, response


@dataclass
class Choice:
    action: np.ndarray
    score: float
    auxiliary: np.ndarray
    tested: int
    feasible: int


def evaluate(servo, state, queue, commands, goals, supports, geometry, *, local=False):
    """原态与横向/转向速度扰动均不能失稳。排序使用两者的平均风险及最坏风险。"""
    from .tracker_pd import DEFAULT, SCALE, check

    trial = servo.trial
    scores, observed = [], []
    for perturbation in (0., .003):
        trial.qpos[:], trial.qvel[:] = state.qpos, state.qvel
        trial.qacc_warmstart[:] = state.qacc_warmstart
        trial.qvel[1] += perturbation
        trial.qvel[5] -= 2*perturbation
        trial.time = state.time
        motors = queue
        score = 0.
        for j, (action, goal, expected) in enumerate(zip(commands, goals, supports, strict=True)):
            motors, trace, side, leg, saturation = servo.apply(
                trial, motors, DEFAULT+SCALE*action, measure=True)
            feet = trial.geom_xpos[servo.ids]
            ok, root, joint, tip = check(trial, feet, goal, side, leg, saturation)
            desired, velocity, plan = goal
            q = trial.qpos
            active = trace[-1] >= 6.
            level = foot_levels(feet, geometry)
            gap = feet[:, 2]-.032-level*geometry[0]
            if (not ok or abs(q[3:7]@desired[3:7]) < .998 or active.sum() < 2
                    or (np.abs(gap[active]) > .025).any()
                    or (level[active] != foot_levels(plan, geometry)[active]).any()
                    or not np.isfinite(trial.qvel).all()):
                return None
            # 只对同相纠偏应用逐足时序硬门。原始闭环校准另做全程换足与承重核对。
            if local and not local(j, trace >= 6.):
                return None
            support = feet[active, :2].mean(0)
            center = trial.subtree_com[servo.model.body("base_link").id, :2]
            relative = center-support
            intended = desired[:2]-plan[active, :2].mean(0)
            desired_gap = plan[:, 2]-.032-foot_levels(plan, geometry)*geometry[0]
            score += (root/.002)**2+(joint/.025)**2+(tip/.005)**2
            score += np.sum((q[4:7]-desired[4:7])**2)/.005**2
            score += np.sum((trial.qvel[:3]-velocity[:3])**2)/.03**2
            score += np.sum((relative-intended)**2)/.05**2+np.sum((gap-desired_gap)**2)/.01**2
            score += np.mean((trace >= 6.) != expected)*.25
            if not perturbation:
                observed.append((q.copy(), trial.qvel.copy(), feet.copy(), trace[-1]))
        scores.append(score)
    fields = [np.asarray(a) for a in zip(*observed, strict=True)]
    return .5*(np.mean(scores)+max(scores)), response(*fields, geometry)


def choose(servo, state, queue, seeds, goals, support, geometry, *, local=False):
    """比较优化解和原始逆算解之间的保守候选，全部经 float32 发令后再验证。"""
    from .tracker_pd import DEFAULT, SCALE

    if len(goals) > 2:
        # 重规划跨多拍。由当前状态顺推电机响应，逐拍校正 WBC 逆算初值。
        trial = mujoco.MjData(servo.model)
        trial.qpos[:], trial.qvel[:] = state.qpos, state.qvel
        trial.qacc_warmstart[:] = state.qacc_warmstart
        trial.time = state.time
        motors = queue
        optimized = []
        for k in range(len(goals)):
            end = min(k+2, len(goals))
            target = servo.solve(trial, motors, seeds[k:end], goals[end-1])
            action = ((target-DEFAULT)/SCALE).astype(np.float32)
            optimized.append(DEFAULT+SCALE*action)
            motors = servo.apply(trial, motors, optimized[-1])
        primary = optimized[0]
    else:
        primary = servo.solve(state, queue, seeds, goals[-1])
        optimized = seeds
    alternate = .8*primary+.2*seeds[0]
    if np.allclose(primary, alternate, atol=1.e-7, rtol=0.):
        alternate = primary+np.tile([.0001, -.0001, .0001], 4)
    commands = ((np.asarray(optimized)-DEFAULT)/SCALE).astype(np.float32)
    choices = []
    for target in (primary, alternate):
        commands[0] = (target-DEFAULT)/SCALE
        result = evaluate(servo, state, queue, commands, goals, support, geometry, local=local)
        if result is not None:
            choices.append((result[0], commands[0].copy(), result[1]))
    if not choices:
        return None
    score, action, auxiliary = min(choices, key=lambda row: row[0])
    return Choice(action, float(score), auxiliary, 2, len(choices))
