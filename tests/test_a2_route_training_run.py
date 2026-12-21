# Copyright (c) 2026-2027 zh
"""内容：从冻结 ETH 初始化路线策略，在独立训练种子上试训十分钟，保存待配对验收的策略。
用法：
    PYTHONPATH=. python tests/test_a2_route_training_run.py <权重> <验收目录>
"""
import json
import sys
from pathlib import Path

import torch
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_eth_training
from src.tasks.locomotion.go2_supermimic.rl.runner import make_go2_supermimic_runner


def run(weights, directory):
    cfg = config_for_eth_training(weights)
    cfg.env.num_envs = 2048
    cfg.env.seed = 17
    cfg.experiment.route_feedback_gain = 1.
    cfg.algo.actor_lr_scale = .02
    cfg.experiment.flat_eval_device = "cuda:1"
    runner = make_go2_supermimic_runner(cfg, device="cuda:0", log_dir=directory)
    try:
        runner.reset_collection()
        frozen = {k: v.clone() for k, v in runner.actor.eth_base.state_dict().items()}
        network = runner.actor.actor.network[-1].weight.detach().clone()
        runner.learn(5)
        start = runner.elapsed
        while runner.elapsed - start < 600 or runner.iteration < 250:
            metric = runner.learn(25)[-1]
        assert metric["nonfinite_steps"] == 0 and metric["control_updates_total"] > 0
        assert all(torch.equal(v, frozen[k]) for k, v in runner.actor.eth_base.state_dict().items())
        assert not torch.equal(network, runner.actor.actor.network[-1].weight)
        assert runner.env.terrain_curriculum.flat_specialist
        runner.save(directory / "candidate.pt")
        # 独立校准中，较高巡航补偿增加承重足滑移。保留相同学习权重并保存校准后的候选。
        runner.actor.cruise_scale.fill_(.98)
        runner.save(directory / "calibrated.pt")
        report = {"iteration":runner.iteration,"training_seconds":runner.elapsed-start,"actor_updates":metric["control_updates_total"],
                  "wm_updates":metric["world_model_updates_total"],"nonfinite_steps":metric["nonfinite_steps"],
                  "eth_unchanged":True,"num_envs":cfg.env.num_envs,"seed":cfg.env.seed}
        (directory / "pilot.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    finally:
        runner.close()
        runner.env.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
