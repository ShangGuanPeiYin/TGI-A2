# Copyright (c) 2026-2027 zh
"""A2 双分支训练验证，需显式运行。普通单测不会主动启动学习。

短检查使用项目 Python，示例如下。
python tests/test_a2_visual_training_run.py --device cpu --num-envs 8 --expert logs/a2_visual_experts/20261229_1531_verified/bank --output logs/a2_visual_smoke_$(date +%Y%m%d_%H%M%S) --horizon 8 --max-iterations 1 --smoke
实训验证用 --validate，要求 ≥600 s 的迭代、通过预热且世界模型、策略、价值均有实际更新。
使用 --probe --max-iterations 1 测一次正式规模吞吐和资源，不得作为训练续点。
无上述标识则完整运行至明确的轮数上限，终态检查同实训验证。
"""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == "__main__":
    from src.tasks.locomotion.a2_visual.training import train_main
    train_main(sys.argv[1:])
