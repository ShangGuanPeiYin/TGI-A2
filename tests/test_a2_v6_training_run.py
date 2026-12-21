# Copyright (c) 2026-2027 zh
"""显式启动 V6，验收正式训练结束时的模型、课程和实际训练时长。
用法：PYTHONPATH=. python tests/test_a2_v6_training_run.py <V5权重> <新实验目录>
"""
import argparse
import json
from pathlib import Path

import torch

from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
from src.tasks.locomotion.go2_supermimic.rl.training import launch_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    options = SuperMimicTrainConfig(resume=args.source, num_envs=4096, device="cuda:0", seed=17,
                                   reset_critic=True, continue_run=True, a2_v6_start=110000,
                                   max_iterations=135000, log_root=str(args.output), run_name="reverse_v6")
    directory = launch_training("Unitree-A2-SuperMimic-Course", options)
    report = json.loads((directory / "timing_summary.json").read_text())["run"]
    end = report["final_iteration"]
    assert report["start_iteration"] == 110000 and end > 110500
    assert report["runner_internal_seconds"] >= 600
    assert report["new_training_real_steps"] == (end-110000)*4096*8
    checkpoint = torch.load(directory / f"model_{end}.pt", map_location="cpu", weights_only=False)
    assert checkpoint["a2_v6"] and checkpoint["iteration"] == end
    for name in ("actor", "critic", "world_model"):
        assert all(torch.isfinite(t).all() for t in checkpoint[name].values())
    assert list((directory / "reverse_evaluation").glob("gate_*.json"))
    print("V6 training integrity checks passed", report, flush=True)


if __name__ == "__main__":
    main()
