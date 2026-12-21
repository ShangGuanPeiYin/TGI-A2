# Copyright (c) 2026-2027 zh
"""
内容：
    读取SuperMimic播放配置与检查点，只装配策略和归一化统计。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from src.config.go2.go2_reference_supermimic_config import Go2ReferenceCfg

from ..config.robots import config_for_robot, robot_in_snapshot
from ..config.loading import apply_settings, read_settings
from .deployment import checkpoint_actor, predictor_weights


@dataclass(frozen=True)
class PlaybackSource:
    """训练配置与CPU检查点；播放覆盖施加到独立的配置副本。"""

    cfg: Go2ReferenceCfg
    checkpoint: dict


def load_playback_source(checkpoint_file: str | Path) -> PlaybackSource:
    """读取本项目检查点及同目录任务快照，不创建仿真。"""
    path = Path(checkpoint_file).expanduser().resolve()
    settings, _ = read_settings(path.parent / "task_config.json")
    cfg = config_for_robot(robot_in_snapshot(settings))
    apply_settings(cfg, settings, replace_mappings=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if cfg.robot_name == "a2" and cfg.terrain.course_v6 != ("a2_v6" in checkpoint):
        raise ValueError("Reverse course snapshot and checkpoint must match")
    if cfg.robot_name == "a2" and cfg.terrain.tgi != ("tgi" in checkpoint):
        raise ValueError("TGI snapshot and checkpoint must match")
    return PlaybackSource(cfg, checkpoint)


def build_playback_policy(source: PlaybackSource, adapter) -> torch.nn.Module:
    """按检查点网络结构加载策略，允许修改播放环境配置。"""
    if adapter.cfg.robot_name == "a2":
        saved = source.checkpoint["spec"]["semantic_id"]
        if saved != adapter.task.spec.semantic_id:
            raise ValueError(f"Checkpoint observations use {saved}; playback requires {adapter.task.spec.semantic_id}")
        adapter.task.foothold_predictor.load_state_dict(predictor_weights(source.checkpoint))
        adapter.task.foothold_predictor.eval()
    policy, _ = checkpoint_actor(source.checkpoint)
    policy = policy.to(adapter.device)
    if adapter.cfg.experiment.eth_residual:
        adapter.task.eth_base = policy.eth_base
        if adapter.cfg.terrain.course_v2:
            adapter.task.v2_actor = policy
    return policy
