# Copyright (c) 2026-2027 zh
"""内容：按任务标识构建机器人配置，训练、评估和旧 Go2 快照共用此入口。"""

import math

from src.config.go2.go2_reference_supermimic_config import Go2ReferenceCfg


def robot_for_task(task_id):
    return "a2" if task_id == "Unitree-A2-SuperMimic-Course" else "go2"


def config_for_robot(robot_name):
    cfg = Go2ReferenceCfg()
    if robot_name == "go2":
        return cfg
    if robot_name != "a2":
        raise ValueError(f"Unknown robot in task configuration: {robot_name}")
    from src.assets.robots.a2.a2_robot import configure_robot
    from ..mdp.a2_course import configure_course, TROT_SCALES
    from ..mdp.a2_perception import configure_perception

    cfg.robot_name = robot_name
    cfg.terrain.course_v2 = False
    cfg.terrain.course_v3 = False
    cfg.terrain.course_v4 = False
    cfg.terrain.course_v5 = False
    cfg.terrain.v5_full = False
    cfg.terrain.v5_up_share = .45
    # 晋级后各方向的楼梯回合份额，依次为 20 cm 的 3+3、4+2、2+4、8 和 40 级。
    cfg.terrain.v5_promoted_20cm = (.08, .17, .10, .20, .30)
    cfg.terrain.course_v6 = False
    cfg.terrain.tgi = False
    cfg.reward.scales.foot_impact = 0.
    cfg.terrain.posture_course = False
    cfg.terrain.trot_course = False
    for name in TROT_SCALES:
        setattr(cfg.reward.scales, name, 0.)
    cfg.reward.scales.front_leg_clearance = 0.
    cfg.terrain.v6_reference = ''
    cfg.terrain.reverse_residual_max = .10
    cfg.reward.stair_gait_fraction = .50
    cfg.reward.stair_slip_fraction = .50
    cfg.reward.descent_drop_speed = .85
    cfg.reward.scales.flat_front_shank = cfg.reward.scales.up_leg_contact = 0.
    for name in ("short_swing", "short_stance", "front_edge_clearance", "under_tread", "descent_overspeed"):
        setattr(cfg.reward.scales, name, 0.)
    configure_robot(cfg)
    configure_course(cfg)
    configure_perception(cfg)
    # Warp 的接触表由所有环境共享，按每环境 48 个槽分配。
    cfg.sim.nconmax = 48
    # 短想象和渐增的策略步长降低早期动力学误差的累积。
    cfg.algo.horizon = 8
    cfg.algo.warmup_iterations = 100
    cfg.algo.actor_ramp_iterations = 400
    cfg.algo.learning_rate = 0.0003
    cfg.algo.actor_lr_scale = 0.5
    cfg.algo.wm_batch = 256
    cfg.algo.imag_batch = 256
    cfg.algo.wm_updates = 4
    cfg.algo.wm_hidden = (512, 512, 512)
    cfg.algo.replay_capacity = 96
    cfg.algo.archive_size = 2048
    cfg.algo.collect_steps = 8
    cfg.algo.critic_epochs = 2
    cfg.algo.critic_minibatches = 2
    cfg.algo.actor_optimizer = "adam"
    cfg.algo.wm_optimizer = "adam"
    cfg.algo.compile_imagination = False
    cfg.runner.wm_compile = False
    cfg.runner.cuda_graph = False
    cfg.runner.wm_bf16 = False
    cfg.runner.actor_bf16 = False
    cfg.runner.critic_bf16 = False
    cfg.runner.imag_microbatch = 128
    cfg.runner.critic_microbatch = 512
    cfg.runner.save_interval = 100
    cfg.runner.driver.frac = 0.0
    cfg.env.num_envs = 8096
    return cfg


def robot_in_snapshot(settings):
    # 公开的老版本 Go2 权重没有机器人字段。
    return settings["robot_name"] if "robot_name" in settings else "go2"


def config_for_eth_training(checkpoint, *, route_tracking=True):
    """构造 ETH 冻结基线和雷达残差的平地专项训练配置。"""
    from pathlib import Path
    from ..mdp.a2_course import configure_eth_course
    from ..mdp.a2_perception import configure_perception

    cfg = config_for_robot("a2")
    cfg.experiment.eth_residual = True
    cfg.experiment.route_tracking = route_tracking
    configure_perception(cfg)
    cfg.experiment.eth_checkpoint = str(Path(checkpoint).expanduser().resolve(strict=True))
    configure_eth_course(cfg)
    return cfg


def configure_a2_v2(cfg, start):
    """从已训练的双段路线策略开启独立的混合地形阶段。"""
    from ..mdp.a2_course import configure_v2_rewards
    from ..mdp.a2_course_terrain import stair_dimensions

    if cfg.robot_name != "a2" or not cfg.experiment.route_tracking or not cfg.experiment.eth_residual:
        raise ValueError("V2 migration requires an A2 ETH route policy")
    if cfg.terrain.course_v2 or start <= 0:
        raise ValueError("Use a positive source iteration for a one-time V2 migration")
    cfg.terrain.course_v2 = True
    cfg.terrain.stairs_only = False
    cfg.terrain.curriculum = True
    cfg.terrain.core_rows = len(stair_dimensions(cfg.terrain)[0])
    cfg.terrain.field_cache_dir = "logs/heightfields/a2_course_v2"
    cfg.algo.schedule_start = start
    cfg.algo.learning_rate = 2e-4
    cfg.algo.actor_lr_scale = .15
    cfg.algo.actor_ramp_iterations = 300
    cfg.algo.lr_decay_iterations = 30000
    cfg.algo.lr_final_frac = .30
    cfg.algo.horizon = 8
    cfg.runner.max_iterations = start + cfg.algo.lr_decay_iterations
    cfg.experiment.flat_eval_device = None
    cfg.domain_randomization.friction_range = (.5, 1.3)
    cfg.domain_randomization.base_mass_range = (-1., 1.)
    cfg.domain_randomization.pd_gain_range = (.95, 1.05)
    configure_v2_rewards(cfg)


def configure_a2_v3(cfg, start):
    """沿用 V2 的混合地形与网络，只重启优化排期和高台阶采样。"""
    if cfg.robot_name != "a2" or not cfg.terrain.course_v2 or cfg.terrain.course_v3:
        raise ValueError("V3 migration requires an A2 V2 checkpoint")
    if start - cfg.algo.schedule_start < 1000:
        raise ValueError("V3 requires a fully transitioned V2 actor")
    cfg.terrain.course_v3 = True
    cfg.reward.min_clearance = .14
    cfg.reward.fall_angle = math.radians(65.)
    cfg.reward.scales.stair_height_progress = 1.2
    cfg.domain_randomization = Go2ReferenceCfg().domain_randomization
    cfg.commands.initial_ranges = ((.30, .70), *cfg.commands.initial_ranges[1:])
    cfg.algo.schedule_start = start
    cfg.algo.learning_rate = 1.5e-4
    cfg.algo.actor_lr_scale = 2.5e-5 / cfg.algo.learning_rate
    cfg.algo.actor_ramp_iterations = 200
    cfg.algo.lr_decay_iterations = 25000
    cfg.algo.lr_final_frac = 8e-6 / 2.5e-5
    cfg.runner.max_iterations = start + cfg.algo.lr_decay_iterations


def configure_a2_v4(cfg, start):
    """在 V3 末段策略上训练摆腿、越缘和可变长度楼梯，价值函数重新预热。"""
    from ..mdp.a2_course import V4_REWARD_SCALES
    from ..mdp.a2_course_terrain import stair_dimensions

    if cfg.robot_name != "a2" or not cfg.terrain.course_v3 or cfg.terrain.course_v4:
        raise ValueError("V4 migration requires an A2 V3 checkpoint")
    if start - cfg.algo.schedule_start < 1000:
        raise ValueError("V4 requires a fully transitioned V3 actor")
    cfg.terrain.course_v4 = True
    cfg.terrain.core_rows = len(stair_dimensions(cfg.terrain)[0])
    cfg.terrain.patch_size_m = (24., 8.)
    cfg.terrain.field_half_m = 12.5
    cfg.terrain.field_cache_dir = "logs/heightfields/a2_course_v4"
    cfg.env.episode_length_s = 40.
    for name, value in V4_REWARD_SCALES.items():
        setattr(cfg.reward.scales, name, value)
    cfg.algo.schedule_start = start
    cfg.algo.lr_decay_iterations = 25000
    cfg.runner.max_iterations = start + cfg.algo.lr_decay_iterations


def configure_a2_v5(cfg, start):
    """保留连续楼梯地图，独立启用平地残差限幅和两相时长约束。"""
    from ..mdp.a2_course import V5_REWARD_SCALES
    from ..mdp.a2_course_terrain import V5_LAYOUTS

    if cfg.robot_name != "a2" or cfg.terrain.course_v5:
        raise ValueError("V5 migration requires an A2 V3 or V4 checkpoint")
    if not cfg.terrain.course_v4:
        configure_a2_v4(cfg, start)
    elif start <= cfg.algo.schedule_start:
        raise ValueError("V5 requires a trained V4 source")
    cfg.terrain.course_v5 = True
    cfg.terrain.v5_full = True
    cfg.terrain.core_rows = len(V5_LAYOUTS)
    cfg.terrain.field_cache_dir = "logs/heightfields/a2_course_v5"
    cfg.algo.schedule_start = start
    cfg.runner.max_iterations = start + cfg.algo.lr_decay_iterations
    for name, value in V5_REWARD_SCALES.items():
        setattr(cfg.reward.scales, name, value)


def configure_a2_v6(cfg, start):
    """从全地形基准迁移，增加上楼前腿支撑约束，保留网络维度。"""
    from ..mdp.a2_course_terrain import V6_LAYOUTS

    if cfg.robot_name != "a2" or not cfg.terrain.v5_full or cfg.terrain.course_v6:
        raise ValueError("V6 migration requires a full V5 source")
    cfg.terrain.course_v6 = True
    cfg.reward.scales.flat_front_shank = -1.2
    cfg.reward.scales.up_leg_contact = -.9
    cfg.terrain.core_rows = len(V6_LAYOUTS)
    cfg.terrain.field_cache_dir = "logs/heightfields/a2_course_v6"
    cfg.env.episode_length_s = 72.
    cfg.algo.schedule_start = start
    cfg.runner.max_iterations = start + cfg.algo.lr_decay_iterations
