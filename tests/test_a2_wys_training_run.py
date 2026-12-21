# Copyright (c) 2026-2027 zh
"""显式验收。运行 PYTHONPATH=. python tests/test_a2_wys_training_run.py <输出目录>。
8096 行、首次落足拟合提前到预热 100 轮后，使用正式数据量和轮数、600 秒有效训练；检查实际更新、非有限计数和独立轨迹落足误差。
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

from agents.supermimic.interfaces import append_history
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import OBS_TERMS, touchdown_supervision
from src.tasks.locomotion.go2_supermimic.rl.a2_footholds import FPM_WINDOW
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner


@torch.no_grad()
def evaluate_touchdowns(runner):
    """冻结参数，在三个固定出生路线采新轨迹；只统计未跨重置的物理落足。"""
    torch.manual_seed(10037)
    rows = torch.arange(runner.env.num_envs, device=runner.device)
    families = rows % 3
    runner.env.terrain_curriculum.set_route(families, torch.where(families == 0, 0, 5))
    state = runner.env.reset()
    frame = runner.task.observe(state, noisy=True)
    history = frame[:, None].repeat(1, runner.spec.history_length, 1)
    sample = slice(0, 192)
    targets, valid = [], []
    for step in range(16 + FPM_WINDOW):
        if step == 16:
            initial = state.physical[sample].clone()
            inputs = frame[sample, :45].clone()
            support = runner.task.support_latch(state)[sample].clone()
        result = runner.env.step(runner.actor(history))
        done = result.terminated | result.truncated
        if step >= 16:
            targets.append(result.final_state.physical[sample].clone())
            valid.append(~done[sample])
        state = result.next_state
        frame = runner.task.observe(state, noisy=True)
        history = torch.where(done[:, None, None], frame[:, None], append_history(history, frame))
    targets = torch.stack(targets, 1)
    valid = torch.stack(valid, 1).cumprod(1).bool()
    report = {}
    for family, name in enumerate(("flat", "rough", "stairs_20cm_approach")):
        group = families[sample] == family
        _, count, error = touchdown_supervision(runner.task.foothold_predictor, inputs[group],
                                                initial[group], targets[group], valid[group], support[group])
        report[name] = {"labels": int(count), "xy_error_m": float(error) if count else None}
    return report


def verify_first_update(runner):
    """仅用于验收。用切换后逐帧实采的最新观测独立重建五帧历史，比对首次更新的完整种子。"""
    original_add = runner.replay.add
    original_improve = runner.learner.improve
    expected = None
    previous_done = None
    fingerprints = set()
    report = {}
    predictor = runner.task.foothold_predictor
    centers_column = runner.spec.observation_dim - sum(OBS_TERMS)

    def hashes(histories):
        # 回放按 FP16 存历史。每个摘要覆盖全部五帧的落点、高程、掩码和本体量。
        rows = histories.detach().half().contiguous().cpu().numpy()
        return [hashlib.blake2b(row, digest_size=20).digest() for row in rows]

    def add(state, history, action, result):
        nonlocal expected, previous_done
        if not report and bool(predictor.ready):
            frame = history[:, -1]
            centers = frame[:, centers_column:centers_column + 8]
            with torch.no_grad():
                torch.testing.assert_close(centers, predictor(frame[:, :45]), atol=1e-5, rtol=1e-4)
            repeated = frame[:, None].expand_as(history)
            if expected is None:
                expected = repeated.clone()
            else:
                expected = torch.where(previous_done[:, None, None], repeated, append_history(expected, frame))
            assert torch.equal(expected, history), "Mixed online policy history after FPM publication"
            fingerprints.update(hashes(expected))
            previous_done = (result.terminated | result.truncated).clone()
        return original_add(state, history, action, result)

    def improve(seed, **kwargs):
        if not report and bool(predictor.ready):
            seeds = hashes(seed.history)
            assert fingerprints and all(key in fingerprints for key in seeds), "Mixed replay histories in first update"
            assert not kwargs["freeze_actor"], "Acceptance requires an actual Actor update"
            before = int(runner.learner.actor_updates)
            output = original_improve(seed, **kwargs)
            assert int(runner.learner.actor_updates) == before + 1
            report.update(iteration=runner.iteration, matched_seeds=len(seeds),
                          history_length=seed.history.shape[1], mixed_seeds=0)
            fingerprints.clear()
            runner.replay.add = original_add
            runner.learner.improve = original_improve
            return output
        return original_improve(seed, **kwargs)

    runner.replay.add, runner.learner.improve = add, improve
    return report


def main(directory):
    cfg = config_for_robot("a2")
    cfg.env.seed = 17
    cfg.env.num_envs = 8096
    cfg.experiment.fpm_bootstrap_iterations = 100
    runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=directory)
    try:
        switch_check = verify_first_update(runner)
        runner.learn(5)
        start = runner.elapsed
        fitted_windows = []
        while runner.elapsed - start < 600 or not fitted_windows:
            for metrics in runner.learn(10):
                if metrics["perception/fpm_touchdown_labels"]:
                    assert math.isfinite(metrics["perception/fpm_xy_error_m"])
                    fitted_windows.append((metrics["iteration"], metrics["perception/fpm_touchdown_labels"],
                                           metrics["perception/fpm_xy_error_m"]))
            assert runner.iteration < 1200, "Validation did not reach a successful refit in time"
        assert metrics["control_updates_total"] > 0 and metrics["world_model_updates_total"] > 0
        assert metrics["nonfinite_steps"] == 0
        assert bool(runner.task.foothold_predictor.ready)
        coverage = runner.last_fpm_report
        assert coverage["published"] and len(coverage["feet"]) == 4 and switch_check["matched_seeds"] > 0
        for split in ("train", "validation"):
            for name in ("labels", "events", "lanes"):
                counts = coverage[split][name]
                assert len(counts) == 4 and min(counts) >= coverage["limits"][split][name]
        assert all(math.isfinite(error) for error in coverage["validation_xy_error_m"])
        held_out = evaluate_touchdowns(runner)
        assert all(result["labels"] > 0 and math.isfinite(result["xy_error_m"]) for result in held_out.values())
        report = {"iterations": runner.iteration, "training_seconds_after_startup": runner.elapsed - start,
                  "real_steps": runner.real_steps, "nonfinite_steps": metrics["nonfinite_steps"],
                  "control_updates": metrics["control_updates_total"], "refit_windows": fitted_windows,
                  "model_updates": metrics["world_model_updates_total"], "held_out": held_out, "coverage": coverage,
                  "first_update_after_publication": switch_check}
        (directory / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("VALIDATION PASSED", json.dumps(report), flush=True)
    finally:
        runner.close()
        runner.env.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
