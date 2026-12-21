# Copyright (c) 2026-2027 zh
"""内容：在平地上验证 A2 策略的三档速度与逐足步态，可录制 0.5 m/s 首个环境。
用法：
    python scripts/evaluate_a2_flat.py model_0.pt --branch eth --output baseline.json --video baseline.mp4
"""
import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import evaluate_checkpoint


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--branch", choices=("actor", "eth", "paired"), default="actor")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--video", type=Path)
    cli.add_argument("--seed-offset", type=int, default=0)
    args = cli.parse_args()
    evaluate_checkpoint(**vars(args))
