# Copyright (c) 2026-2027 zh
"""内容：装配宇树 A2 点足资产、零位、关节伺服与地面碰撞参数。

MJCF 和网格来自 unitreerobotics/unitree_rl_mjlab 提交 1ea62ce 的 unitree_a2/xmls。
关节参数来自同项目的 a2_constants.py 和 A2 速度策略 deploy.yaml。资产许可见 LICENSE_unitree。
"""

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

A2_XML = Path(__file__).parent / "xmls" / "a2.xml"


def configure_robot(cfg):
    """按 A2 执行器、机身及四腿默认零位更新任务配置。"""
    cfg.init_state.pos = (0.0, 0.0, 0.4)
    cfg.init_state.default_joint = {
        f"{leg}_{joint}_joint": angle
        for leg in ("FL", "FR", "RL", "RR")
        for joint, angle in (("hip", -0.1 if leg.endswith("L") else 0.1), ("thigh", 0.9), ("calf", -1.8))
    }
    cfg.control.stiffness = {"hip": 100., "thigh": 100., "calf": 150.}
    cfg.control.damping = {"hip": 4., "thigh": 4., "calf": 6.}
    cfg.control.effort_limit = {"hip": 120., "thigh": 120., "calf": 180.}
    cfg.control.armature = dict.fromkeys(cfg.control.stiffness, 0.03)
    cfg.control.action_scales = dict.fromkeys(cfg.control.stiffness, 0.25)
    cfg.control.delay_min_lag = cfg.control.delay_max_lag = 0
    cfg.control.delay_hold_prob = 0.
    cfg.control.delay_update_period = 1
    cfg.collision.enable_self_collision = False
    cfg.collision.foot_friction = (0.6, 0.005, 0.0001)


def get_a2_spec():
    return mujoco.MjSpec.from_file(str(A2_XML))


def get_a2_robot_cfg(cfg) -> EntityCfg:
    """将每组关节的物理参数传给真实仿真，保留全部足、腿及机身碰撞。"""
    control = cfg.control
    feet = "^[FR][LR]_foot_collision$"
    collision = cfg.collision
    return EntityCfg(
        spec_fn=get_a2_spec,
        init_state=EntityCfg.InitialStateCfg(pos=tuple(cfg.init_state.pos),
            joint_pos=dict(cfg.init_state.default_joint), joint_vel={".*": 0.0}),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(BuiltinPositionActuatorCfg(
                target_names_expr=(f".*_{joint}_joint",), stiffness=control.stiffness[joint],
                damping=control.damping[joint], effort_limit=control.effort_limit[joint],
                armature=control.armature[joint], delay_min_lag=control.delay_min_lag,
                delay_max_lag=control.delay_max_lag, delay_hold_prob=control.delay_hold_prob,
                delay_update_period=control.delay_update_period,
            ) for joint in ("hip", "thigh", "calf")),
            soft_joint_pos_limit_factor=control.soft_joint_pos_limit_factor,
        ),
        collisions=(CollisionCfg(
            geom_names_expr=(".*_collision",),
            condim={feet: collision.foot_condim, ".*_collision": collision.body_condim},
            priority={feet: collision.foot_priority, ".*": 0},
            friction={feet: tuple(collision.foot_friction)}, solimp={feet: (0.9, 0.95, 0.023)},
            contype=1, conaffinity=int(collision.enable_self_collision),
        ),),
    )
