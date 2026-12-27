# Copyright (c) 2026-2027 zh
"""为 SoftLeg V3 生成带冻结 V5 正向保护的独立评估快照。"""

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tasks.locomotion.a2_stairs.transfer import repair_ascent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Original V5 policy checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    snapshot = repair_ascent(opt.checkpoint, opt.source)
    with opt.output.open("xb") as stream:
        torch.save(snapshot, stream)
    print(f"Evaluation-only V4 checkpoint: {opt.output} (source iteration {snapshot['iteration']})")


if __name__ == "__main__":
    main()
