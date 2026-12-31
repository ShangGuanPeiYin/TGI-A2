# Copyright (c) 2026-2027 zh
"""显式训练运动跟踪器。普通测试不会启动训练。

CPU 单线程按独立种子训练各 150 epoch，实际梯度累计至少 600 s，每次检查留出损失和可恢复性。
python tests/test_a2_tracker_training_run.py --validate --data logs/a2_tracker_data/20261231_1335/data.pt --device cpu --output logs/a2_tracker_validate_$(date +%Y%m%d_%H%M%S)

正式预算平地 BC 150 epoch，20 轮各最多 128 个候选重标，每轮 10 epoch。每 250 次更新存盘。
CUDA_VISIBLE_DEVICES=GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d python tests/test_a2_tracker_training_run.py --data logs/a2_tracker_data/20261231_1335/stairs.pt --rounds 20 --mpc ../../A2-mpc/mpc-wbc --device cuda:0 --num-envs 4096 --seed 623001 --output logs/a2_tracker_train_$(date +%Y%m%d_%H%M%S)
"""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.tasks.locomotion.a2_visual.tracker_training import train_main
    train_main(sys.argv[1:])
