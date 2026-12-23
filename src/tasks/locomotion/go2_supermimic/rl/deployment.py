# Copyright (c) 2026-2027 zh
"""
内容：
    由检查点装配部署策略，并生成与任务配置一致的部署语义元数据。
"""

from __future__ import annotations

from pathlib import Path

import torch

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.export import export_policy
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import make_actor

from ..config.loading import apply_settings, read_settings
from ..config.robots import config_for_robot, robot_in_snapshot
from ..mdp.state_spec import JOINT_NAMES


def deployment_metadata(cfg, *, algorithm, actor) -> dict:
    """网络输入布局取实际策略，物理动作与任务参数取配置快照。"""
    control = cfg.control
    width = actor.observation_dim
    phase_enabled = cfg.experiment.actor_phase
    phase_layout = [{"name": "gait_phase_sin_cos", "width": 2}] if phase_enabled else []
    command_frame = f"{cfg.reward.tracking_linear_frame}_xy_world_yaw"
    info = {
        "algorithm": "moe_history_encoder",
        "inference_action": "deterministic_mean",
        "input_shape": [None, width * actor.history_length],
        "observation_dim": width, "history_length": actor.history_length,
        "observation_layout": [
            {"name": "base_angular_velocity_body", "width": 3},
            {"name": "projected_gravity_body", "width": 3},
            {"name": "joint_position_offset_with_encoder_bias", "width": 12},
            {"name": "joint_velocity", "width": 12},
            {"name": "previous_unscaled_action", "width": 12},
            {"name": f"velocity_command_{command_frame}", "width": 3},
        ] + phase_layout,
        "joint_names": list(JOINT_NAMES), "action_joint_names": list(JOINT_NAMES),
        "default_joint_positions": [float(cfg.init_state.default_joint[name]) for name in JOINT_NAMES],
        "action_scales": [control.action_scales[name] for _ in range(4) for name in ("hip", "thigh", "calf")],
        "joint_target_formula": "default_joint_positions + actions * action_scales",
        "joint_target_coordinate": "encoder",
        "simulation_physical_target_formula": "default_joint_positions + actions * action_scales - encoder_bias",
        "control_dt_seconds": float(cfg.sim.timestep * cfg.control.decimation),
        "command_frame": command_frame,
        "observation_semantics": ("blind_proprioception_and_heading_velocity_command" if cfg.reward.tracking_linear_frame == "heading"
                                  else "blind_proprioception_and_body_xy_world_yaw_command"),
        "history_encoder": {"type": "mixture_of_experts", "input": "blind_observation_history",
                            "latent_dim": int(algorithm.moe_latent_dim),
                            "velocity_dim": 3, "encoded_dim": int(algorithm.moe_latent_dim) + 3,
                            "latent_normalization": "l2_after_mixture", "velocity_normalization": "none",
                            "experts": int(algorithm.moe_expert_num),
                            "gate": "softmax_over_experts",
                            "current_frame_fused_with_latent": True},
        "actor_input_dim": int(algorithm.moe_latent_dim) + 3 + width,
        "actor_input_order": "latent_body_velocity_current_frame",
        "velocity_input": "estimated_current_body_linear_velocity",
        "velocity_estimation": {"dimension": 3, "frame": "body", "time": "current", "units": "m/s",
                                "components": ["vx", "vy", "vz"], "supervision": "same_time_real_state_mse"},
        "gait_phase": {
            "observed": phase_enabled, "columns": [45, 46] if phase_enabled else [],
            "clock": "episode_elapsed_time", "period_seconds": cfg.reward.gait.period,
            "phase_formula": "(round(episode_elapsed_time / control_dt) % (period / control_dt)) / (period / control_dt)",
            "feature_order": ["sin(2*pi*phase)", "cos(2*pi*phase)"],
            "command_magnitude_formula": "l2(command[:2]) + abs(command[2])",
            "moving_condition": "command_magnitude > standing_command_threshold",
            "standing_command_threshold": cfg.reward.gait.command_threshold, "standing_features": "zero",
        },
        "reference_commit": "d9eee9b3f248e5300e636c433255db2c1c3e086a",
    }

    if cfg.robot_name == "a2":
        info["observation_semantics"] = "proprioception_command_and_lidar_at_predicted_footholds"
        info["history_encoder"]["input"] = "perceptive_observation_history"
        if cfg.experiment.route_tracking:
            info["observation_semantics"] = "proprioception_route_tracking_and_foothold_lidar"
            info["observation_layout"].extend([
                {"name": "route_heading_error_sin_cos", "width": 2},
                {"name": "route_lateral_error_left_positive_m", "width": 1},
            ])
            info["route_frame"] = {"origin": "odometry_at_episode_start", "forward": "terrain_positive_x",
                                   "heading_error_rad": "route_yaw_minus_body_yaw",
                                   "lateral_error_m": "body_y_minus_start_y"}
            info["command_frame"] = "route_xy_world_yaw_rate"
            info["observation_layout"][5]["name"] = "velocity_command_route_xy_world_yaw_rate"
        if cfg.terrain.course_v6:
            info["route_frame"]["heading_error_rad"] = "route_yaw_plus_pi_if_reverse_minus_body_yaw"
            info["command_frame"] = "heading_xy_world_yaw_rate"
            factor = 1. - .5 * actor.pace_mix
            info["reverse_control"] = {"residual_fraction_multiplier": actor.reverse_residual,
                                       "base_speed_compensation_mps": [[0., 0.], [-.20, -.14*factor], [-.30, -.08*factor]]}
            info["reverse_control"]["pitch_brake"] = actor.pitch_brake
            info["reverse_control"]["visible_relief_extra"] = actor.reverse_relief_extra
            info["pace_mix"] = actor.pace_mix
            info["observation_layout"][5]["name"] = "velocity_command_heading_xy_world_yaw_rate"
        info["observation_layout"].extend([
            {"name": "predicted_footholds_xy_in_yaw_frame", "width": 8},
            {"name": "lidar_heights_relative_to_base", "width": 100},
            {"name": "lidar_valid_cells", "width": 100}, {"name": "normalized_map_age", "width": 1},
        ])
        info["foot_order"] = ["FL", "FR", "RL", "RR"]
    if cfg.experiment.eth_residual:
        info["algorithm"] = "frozen_eth_a2_plus_moe_residual"
        info["eth_base"] = {"input_columns": [*range(6), *range(42, 45), *range(6, 42)],
                            "input_source": "latest_raw_frame", "normalization_in_graph": True,
                            "action_scale_rad": .25, "residual_limit_rad": .10}
        if cfg.terrain.course_v2:
            info["eth_base"].update(input_source="route_corrected_command_in_graph",
                                    v2_mix=actor.v2_mix, legacy_low_speed_scale=1.12, v2_low_speed_scale=1.,
                                    cruise_scale=float(actor.cruise_scale),
                                    residual_limit_rad=(actor.residual_limit * .25).tolist())
            if actor.cadence_control:
                info["eth_base"]["cadence_control"] = {
                    "flat_residual_fraction": actor.flat_fraction, "flat_command_scale": actor.flat_scale,
                    "forward_flat_scale_by_mps": [[.30, actor.flat_scale - .03 * actor.pace_mix],
                                                  [.50, actor.flat_scale]],
                    "relief_ramp_m": [actor.relief_start, actor.relief_end],
                    "projected_gravity_abs_x_ramp": [actor.tilt_start, actor.tilt_start + actor.tilt_width],
                    "residual_max_frames": actor.history_length,
                }
                if actor.v5_full:
                    info["eth_base"]["cadence_control"].update(
                        retain_scan_below_valid_cells=2, release_limit_if_history_blind=True)
    return info


def predictor_weights(checkpoint):
    prefix = "foothold_predictor."
    return {key.removeprefix(prefix): value for key, value in checkpoint["world_model"].items()
            if key.startswith(prefix)}


def checkpoint_actor(checkpoint: dict):
    """只从检查点装配actor；部署不分任务策略之外的世界模型与critic。"""
    spec = AlgorithmSpec(**checkpoint["spec"])
    algorithm = SuperMimicConfig(**checkpoint["config"])
    if "eth_base.mlp.0.weight" in checkpoint["actor"]:
        from .eth_policy import EthBase, EthResidualActor, EthRouteActor

        actor = (EthRouteActor(spec, algorithm, EthBase(), 0.) if "route_feedback_gain" in checkpoint["actor"]
                 else EthResidualActor(spec, algorithm, EthBase()))
    else:
        actor = make_actor(spec, algorithm)
    weights = checkpoint["actor"]
    if "tgi" in checkpoint:
        ema = checkpoint["tgi"]["ema"]
        if set(ema) != {name for name, p in actor.named_parameters() if p.requires_grad}:
            raise ValueError("EMA keys do not match trainable actor parameters")
        weights = {**weights, **ema}
    actor.load_state_dict(weights, strict=True)
    if "route_feedback_gain" in checkpoint["actor"] and algorithm.schedule_start:
        elapsed = 1000 if "a2_v4" in checkpoint else checkpoint["iteration"] - algorithm.schedule_start
        actor.set_v2_progress(elapsed, v3="a2_v3" in checkpoint)
        actor.set_cadence_control("a2_v5" in checkpoint, "a2_v5_full" in checkpoint)
        actor.reverse_course = "a2_v6" in checkpoint
        actor.pitch_brake = checkpoint.get("reverse_pitch_brake", False)
        actor.reverse_relief_extra = checkpoint.get("reverse_relief_extra", 0.)
        # 早期倒退快照使用固定的 0.10，后续快照保存当轮实际倍率。
        if "reverse_residual" in checkpoint:
            actor.reverse_residual = checkpoint["reverse_residual"]
        if "pace_mix" in checkpoint:
            actor.pace_mix = checkpoint["pace_mix"]
    return actor.eval().requires_grad_(False), algorithm


def export_checkpoint(checkpoint_path: str | Path, directory: str | Path, *, iteration: int | None = None):
    """读取检查点与同目录任务快照，导出PT/ONNX/JSON三件套。"""
    path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings, _ = read_settings(path.parent / "task_config.json")
    cfg = config_for_robot(robot_in_snapshot(settings))
    apply_settings(cfg, settings, replace_mappings=True)
    actor, algorithm = checkpoint_actor(checkpoint)
    iteration = checkpoint["iteration"] if iteration is None else iteration
    metadata = deployment_metadata(cfg, algorithm=algorithm, actor=actor)
    # 离线重建的 actor 使用 FP32；训练来源精度由检查点执行配置保留。
    metadata["source_network_precision"] = "bf16" if checkpoint["execution"]["actor_bf16"] else "fp32"
    destination = Path(directory).expanduser().resolve()
    if cfg.robot_name == "a2":
        from ..mdp import a2_perception as sensing

        semantics = checkpoint["spec"]["semantic_id"]
        expected = sensing.observation_semantics(cfg.experiment.route_tracking)
        if semantics != expected:
            raise ValueError(f"Checkpoint observations use {semantics}; export requires {expected}")
        weights = predictor_weights(checkpoint)
        predictor = sensing.FootholdPredictor(weights["nominal_xy"])
        predictor.load_state_dict(weights)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"footholds_{iteration}.pt"
        pending = path.with_suffix(".pt.tmp")
        torch.jit.script(predictor.eval()).save(str(pending))
        pending.replace(path)
        metadata["observation_semantic_id"] = semantics
        metadata["foothold_predictor"] = {
            "file": path.name, "input_columns": [0, 45], "column_interval": "half_open",
            "input_normalization_in_graph": True, "ready": bool(predictor.ready),
            "source": "leggedrobotics/foothold-prediction-model@284555bddc9ef4817d82be0a3f6491fbe7a32af4",
            "patch_size": [5, 5], "patch_offsets_cells": [-2, -1, 0, 1, 2],
            "patch_axis_order": ["x", "y"], "index_rounding": "nearest_even",
            "grid_axis_order": ["x", "y"], "grid_shape": [sensing.NX, sensing.NY],
            "grid_origin_xy_m": [sensing.X_MIN, sensing.Y_MIN], "grid_resolution_m": sensing.RESOLUTION,
            "grid_frame": "heading_at_scan_time", "out_of_bounds_or_unknown": "zero_height_and_invalid",
            "height_reference": "current_base_z", "scan_period_s": sensing.SCAN_PERIOD,
            "max_map_age_s": sensing.MAX_AGE,
        }
    outputs = export_policy(actor, destination, iteration=iteration, metadata=metadata)
    if cfg.robot_name == "a2":
        outputs["footholds"] = path
    return outputs
