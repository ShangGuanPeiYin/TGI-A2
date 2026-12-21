# Copyright (c) 2026-2027 zh
"""内容：用真实平地专项环境验收 ETH 冻结、残差优化及非有限计数。
用法：
    PYTHONPATH=. python tests/test_a2_eth_training_run.py <ETH权重> <验收目录>
"""

import argparse
import json
from pathlib import Path

import torch

from src.tasks.locomotion.go2_supermimic.config.robots import config_for_eth_training
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cfg = config_for_eth_training(args.weights)
    cfg.env.seed = 17
    cfg.env.num_envs = 8096
    cfg.experiment.fpm_bootstrap_iterations = 100
    runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=args.directory)
    try:
        frozen = {k: v.clone() for k, v in runner.actor.eth_base.state_dict().items()}
        runner.reset_collection()
        reference_input = runner.history[:64].clone()
        with torch.no_grad():
            initial = runner.actor.residual_action(reference_input)
            assert torch.count_nonzero(initial) == 0
            assert torch.equal(runner.actor(reference_input), runner.actor.eth_action(reference_input))
        runner.save(args.directory / "model_0.pt")
        runner.learn(5)
        start = runner.elapsed
        while runner.elapsed - start < 600 or runner.iteration <= 115:
            metrics = runner.learn(10)[-1]
        assert metrics["control_updates_total"] > 0 and metrics["world_model_updates_total"] > 0
        assert metrics["nonfinite_steps"] == 0 and runner.last_fpm_report["published"]
        assert all(torch.equal(v, frozen[k]) for k, v in runner.actor.eth_base.state_dict().items())
        with torch.no_grad():
            residual = runner.actor.residual_action(reference_input).abs().max().item() * .25
        assert 0 < residual <= .100001
        assert (runner.env.terrain_curriculum.family_ids == 0).all()
        report = dict(iterations=runner.iteration, training_seconds=runner.elapsed-start,
                      control_updates=metrics["control_updates_total"], model_updates=metrics["world_model_updates_total"],
                      nonfinite_steps=metrics["nonfinite_steps"], max_residual_rad=residual,
                      eth_unchanged=True, coverage=runner.last_fpm_report)
        (args.directory / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print("ETH TRAINING VALIDATION PASSED", json.dumps(report), flush=True)
    finally:
        runner.close()
        runner.env.close()


if __name__ == "__main__":
    main()
