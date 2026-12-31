# Copyright (c) 2026-2027 zh
"""运动跟踪器独立自然起点评估。

python scripts/a2_tracker.py --data logs/a2_tracker_data/20261231_1335/stairs_L11_disjoint.pt --split validation --checkpoint logs/run/latest.pt --device cpu --num-envs 8 --course 0 --level 0 --output logs/a2_tracker_eval_$(date +%Y%m%d_%H%M%S)
"""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.tasks.locomotion.a2_visual.tracker_training import evaluate_main
    evaluate_main(sys.argv[1:])
