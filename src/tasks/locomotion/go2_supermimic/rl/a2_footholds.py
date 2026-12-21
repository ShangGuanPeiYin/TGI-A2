# Copyright (c) 2026-2027 zh
"""内容：按 Watch Your Step 排期在当前策略轨迹上从头拟合并发布四足预测器。"""

import json
import math
import time

import torch
from torch.nn import functional as F

from src.third_party.watch_your_step.model import FootPredictor, NormalizedFootPredictor
from ..mdp.a2_perception import foothold_labels_with_events
from ..mdp.state_spec import FOOT_NAMES


FPM_WINDOW = 32


def _sampling_plan(replay, experiment):
    """保留后续 0.64 秒真实转移；尽量使用约 50 万个独立决策起点。"""
    if replay.capacity <= FPM_WINDOW or experiment.fpm_samples < 2:
        raise ValueError("FPM requires a replay longer than the label horizon and at least two samples")
    if min(experiment.fpm_refit_iterations, experiment.fpm_epochs, experiment.fpm_batch_size) < 1:
        raise ValueError("FPM refit interval, epochs and batch size must be positive")
    starts = min(replay.capacity - FPM_WINDOW,
                 max(16, math.ceil(experiment.fpm_samples / replay.num_envs)))
    lanes = min(replay.num_envs, max(2, math.ceil(experiment.fpm_samples / starts)))
    return starts, lanes


@torch.no_grad()
def _trajectory_dataset(replay, starts, lanes):
    """连续回放按环境拆批。一次只取物理状态、承重 latch 和真实决策帧的前45维。"""
    absolute = torch.arange(replay.clock - starts - FPM_WINDOW, replay.clock, device=replay.device)
    slots = absolute % replay.capacity
    lane_order = torch.randperm(replay.num_envs, device=replay.device)[:lanes]
    # 保留独立环境的轨迹验证，避免邻接时间帧落入训练和验证两边。
    train_lanes = min(lanes - 1, max(1, int(.8 * lanes)))
    datasets = []
    for group in (lane_order[:train_lanes], lane_order[train_lanes:]):
        batches = []
        events = torch.zeros(4, dtype=torch.long)
        envs = torch.zeros_like(events)
        for rows in group.split(256):
            rid = rows[:, None]
            # 作者的反向时序标签在 CPU 上运行，避免每个触地判断都同步 GPU。
            physical = replay.states.physical[slots, rid].cpu()
            done = replay.done[slots, rid].cpu()
            latch = replay.states.memory[slots, rid, -4:].bool().cpu()
            targets, valid, next_event = foothold_labels_with_events(physical, done, latch, max_steps=FPM_WINDOW)
            if replay.history_storage == "full":
                inputs = replay.histories[slots[:starts], rid, -1, :45]
            else:
                inputs = replay.observation_frames[absolute[:starts] % replay.frame_capacity, rid, :45]
            valid = valid[:, :starts]
            # 相邻决策可能指向同一只脚同一次承重。每行独立按目标时刻计数，
            # 将所有无效决策送到额外的哨兵列，丢弃该列。
            length = latch.shape[1]
            referenced = torch.zeros(len(rows), length + 1, 4, dtype=torch.bool)
            referenced.scatter_(1, torch.where(valid, next_event[:, :starts], length), True)
            events += referenced[:, :length].sum((0, 1))
            envs += valid.any(dim=1).sum(dim=0)
            selected = valid.any(-1)
            batches.append((inputs.cpu()[selected].float(), targets[:, :starts][selected], valid[selected]))
        x, targets, valid = (torch.cat(column) for column in zip(*batches))
        coverage = {"labels": valid.sum(0).tolist(), "events": events.tolist(), "lanes": envs.tolist()}
        datasets.append((x, targets, valid, coverage))
    return datasets


def _refit(predictor, training, validation, cfg, device):
    """沿用官方模型、训练集标准化、Adam 和 Huber；四足缺失标签按足屏蔽。"""
    x, targets, valid, _ = training
    val_x, val_targets, val_valid, _ = validation
    candidate = NormalizedFootPredictor(FootPredictor(45, 8), x.mean(0), x.std(0).clamp_min(1e-6)).to(device)
    optimizer = torch.optim.Adam(candidate.parameters(), lr=5e-3)
    for _ in range(cfg.fpm_epochs):
        for rows in torch.randperm(len(x)).split(cfg.fpm_batch_size):
            output = candidate(x[rows].to(device)).reshape(-1, 4, 2)
            labels, mask = targets[rows].to(device), valid[rows].to(device)
            errors = F.huber_loss(output, labels, reduction="none", delta=.01).mean(-1)
            loss = torch.where(mask, errors, 0.).sum() / mask.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        candidate.eval()
        distance = torch.zeros(4, dtype=torch.float64, device=device)
        previous = torch.zeros_like(distance)
        compare = bool(predictor.ready)
        for begin in range(0, len(val_x), cfg.fpm_batch_size):
            batch = slice(begin, begin + cfg.fpm_batch_size)
            inputs, target, valid = val_x[batch].to(device), val_targets[batch].to(device), val_valid[batch].to(device)

            def error_sum(network):
                errors = (network(inputs).reshape(-1, 4, 2) - target).norm(dim=-1)
                return torch.where(valid, errors, 0.).sum(dim=0, dtype=torch.float64)

            distance += error_sum(candidate)
            if compare:
                previous += error_sum(predictor.normalized)
        count = int(val_valid.sum())
        per_foot_error = distance / val_valid.sum(0).to(device)
        mean_error = float(distance.sum() / count)
        if not torch.isfinite(per_foot_error).all():
            raise FloatingPointError("Non-finite held-out foothold error; candidate was not installed")
        # 同一批有效标签逐足对照，若整体误差增加则保留原模型及策略回放历史。
        published = not compare or bool(distance.sum() <= previous.sum())
        if published:
            predictor.normalized.load_state_dict(candidate.state_dict())
            predictor.ready.fill_(True)
        previous_errors = (previous / val_valid.sum(0).to(device)).tolist() if compare else None
        installed_error = mean_error if published else float(previous.sum() / count)
    return count, installed_error, per_foot_error.tolist(), previous_errors, published


def fit_foothold_predictor(runner):
    """预热后采集一段新轨迹，然后在每个重拟合周期发布一次冻结的预测器。"""
    cfg = runner.env.cfg.experiment
    replay = runner.replay
    model = runner.model
    model.last_fpm_count.zero_()
    model.last_fpm_error.zero_()
    starts, lanes = _sampling_plan(replay, cfg)
    record_iterations = math.ceil((starts + FPM_WINDOW) / min(runner.config.collect_steps, replay.capacity))
    if cfg.fpm_refit_iterations < record_iterations:
        raise ValueError("FPM refit interval must cover the rollout collection window")
    first = cfg.fpm_bootstrap_iterations + record_iterations
    if runner.iteration < first or (runner.iteration - first) % cfg.fpm_refit_iterations:
        return False
    if replay.size < starts + FPM_WINDOW:
        return False
    began = time.monotonic()
    print(f"[FPM] Refit at iteration {runner.iteration}: {lanes} lanes, {starts} decision frames per lane.", flush=True)
    training, validation = _trajectory_dataset(replay, starts, lanes)
    limits = {
        "train": {"labels": cfg.fpm_min_train_labels, "events": cfg.fpm_min_train_events,
                  "lanes": cfg.fpm_min_train_lanes},
        "validation": {"labels": cfg.fpm_min_validation_labels, "events": cfg.fpm_min_validation_events,
                       "lanes": cfg.fpm_min_validation_lanes},
    }
    if min(v for group in limits.values() for v in group.values()) < 1:
        raise ValueError("Per-foot publication limits must be positive")
    report = {"iteration": runner.iteration, "feet": list(FOOT_NAMES), "train": training[3],
              "validation": validation[3], "limits": limits, "published": False, "validation_xy_error_m": None}
    enough = all(min(report[split][key]) >= threshold for split, group in limits.items()
                 for key, threshold in group.items())
    if enough and len(training[0]) >= 2:
        count, error, errors, previous, published = _refit(
            model.foothold_predictor, training, validation, cfg, runner.device)
        model.last_fpm_count.fill_(count)
        model.last_fpm_error.fill_(error)
        report.update(published=published, validation_xy_error_m=errors, previous_xy_error_m=previous)
    runner.last_fpm_report = report
    print(f"[FPM] Publication: {json.dumps(report, allow_nan=False)}", flush=True)
    print(f"[FPM] Complete: {len(training[0])} training frames, elapsed={time.monotonic()-began:.2f}s.", flush=True)
    return report["published"]
