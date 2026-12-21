# Copyright (c) 2026-2027 zh
"""V6 上行和倒退下行的保留集评估。
用法：
    python scripts/evaluate_a2_v6.py model_110000.pt --mode baseline --output baseline.json
    python scripts/evaluate_a2_v6.py model_115500.pt --mode down40 --seed 12017 --output down40.json
"""
import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.go2_supermimic.rl.a2_v6_evaluation import evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=("baseline", "gate", "final", "reference", "down40", "long40", "noisy", "lost_scan"), required=True)
    parser.add_argument("--targets", type=int, nargs=2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode in ("gate", "noisy", "lost_scan") and not args.targets:
        parser.error("Gate evaluation requires two target rows")
    evaluate(**vars(args))
