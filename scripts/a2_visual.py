# Copyright (c) 2026-2027 zh
"""独立评估感知策略，或做显式短冒烟。正式训练须经 tests/test_a2_visual_training_run.py。

python scripts/a2_visual.py evaluate --checkpoint logs/run/model_250.pt --expert logs/a2_visual_experts/20261229_1531_verified/bank --device cpu --num-envs 8 --output logs/a2_eval_$(date +%Y%m%d_%H%M%S) --level 11
python scripts/a2_visual.py train --smoke --expert logs/a2_visual_experts/20261229_1531_verified/bank --device cpu --num-envs 8 --output logs/a2_smoke_$(date +%Y%m%d_%H%M%S) --horizon 8 --max-iterations 1
"""

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == "__main__":
    from src.tasks.locomotion.a2_visual.training import evaluate_main, train_main

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("train", "evaluate"))
    mode, rest = parser.parse_known_args()
    if mode.mode == "evaluate":
        evaluate_main(rest)
    elif "--smoke" in rest:
        train_main(rest)
    else:
        parser.error("Use tests/test_a2_visual_training_run.py for formal training")
