# Copyright (c) 2026-2027 zh
"""用 A2 名义惯量检验第一级分层静态支撑。用法 python tools/a2_stair_reach.py"""

from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares, linprog

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.assets.robots.a2.a2_robot import get_a2_spec
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import FOOT_NAMES, JOINT_NAMES


def check():
    spec = get_a2_spec()
    for geom in spec.geoms:
        if geom.name.endswith("_collision"):
            geom.conaffinity = 0
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(2., 2., .1), contype=0, conaffinity=1)
    for level in range(1, 5):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(.1, 1.1, .0125),
                               pos=(.2*level-.1, 0., .2*level-.0125), contype=0, conaffinity=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    cfg = config_for_robot("a2")
    joints = [model.joint(name).id for name in JOINT_NAMES]
    sites = [model.site(name).id for name in FOOT_NAMES]
    bounds = model.jnt_range[joints]
    effort = np.array([cfg.control.effort_limit[name.split("_")[1]] for name in JOINT_NAMES])
    data.qpos[:3] = (-.16, 0., .46)
    pitch = -.38
    data.qpos[3:7] = (np.cos(pitch/2), 0., np.sin(pitch/2), 0.)
    feet = np.array([[.1, .18, .232], [.1, -.18, .232], [-.42, .18, .032], [-.42, -.18, .032]])

    def error(q):
        data.qpos[7:] = q
        mujoco.mj_forward(model, data)
        return (data.site_xpos[sites]-feet).flatten()

    q0 = [cfg.init_state.default_joint[name] for name in JOINT_NAMES]
    solution = least_squares(error, q0, bounds=bounds.T, gtol=1e-12)
    residual = np.max(abs(error(solution.x)))
    if not solution.success or residual > 1e-5:
        raise RuntimeError("Inverse kinematics did not converge")
    for pair in data.contact:
        if not any(model.geom(i).name.endswith("_foot_collision") for i in pair.geom):
            raise RuntimeError("Non-foot contact")
    # 用四个垂直反力平衡浮动基，最小化各关节最大力矩占比。
    jac = np.zeros((3, model.nv))
    support = []
    for site in sites:
        mujoco.mj_jacSite(model, data, jac, None, site)
        support.append(jac[2].copy())
    matrix = np.stack(support, 1)
    rhs = data.qfrc_bias
    problem = linprog([0., 0., 0., 0., 1.],
                      A_eq=np.c_[matrix[:6], np.zeros(6)], b_eq=rhs[:6],
                      A_ub=np.c_[np.vstack((matrix[6:], -matrix[6:])), -np.tile(effort, 2)],
                      b_ub=np.r_[rhs[6:], -rhs[6:]], bounds=[(5., None)]*4+[(0., 1.)])
    if not problem.success:
        raise RuntimeError("No static force balance within torque limits")
    print("Foot error (m)", residual, "normal loads (N)", problem.x[:4],
          "peak torque fraction", problem.x[-1], "joint margin (rad)",
          np.min(np.abs(bounds-solution.x[:, None])))


if __name__ == "__main__":
    check()
