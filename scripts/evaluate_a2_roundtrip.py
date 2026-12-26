# Copyright (c) 2026-2027 zh
"""三训练种子完整往返验收。用法见 --help。"""

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.a2_stairs.evaluation import evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs=3)
    parser.add_argument("--condition", choices=("clean", "noisy", "lost_scan", "offset", "low_friction"), default="clean")
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    report = evaluate(args.checkpoints, args.device, args.condition)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
