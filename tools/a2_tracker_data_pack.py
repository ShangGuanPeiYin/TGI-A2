# Copyright (c) 2026-2027 zh
"""按整条路线封装已经完成物理校准的标签。

项目环境示例：
python -B -m tools.a2_tracker_data_pack --pd logs/tracker/pd/flat* --output logs/tracker/data.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.tasks.locomotion.a2_visual.tracker_data import FORMAT, TrackerData
from src.tasks.locomotion.a2_visual.tracker_pd import SUBSTEPS


def record(path, split):
    report = json.loads((path/"report.json").read_text())
    source = Path(report["source"])
    cfg = json.loads((source/"config.json").read_text())
    with np.load(source/"raw.npz", allow_pickle=False) as archive:
        raw = dict(archive)
    with np.load(path/"pd.npz", allow_pickle=False) as archive:
        pd = dict(archive)
    n = len(pd["action"])
    idx = np.arange(n)*SUBSTEPS
    if (report["frames"] != n or report["valid"] != int(pd["valid"].sum())
            or not np.array_equal(pd["next_qpos"][:-1], pd["qpos"][1:])
            or not np.array_equal(pd["next_qvel"][:-1], pd["qvel"][1:])):
        raise ValueError(f"Inconsistent route metadata in {path}")
    if not pd["valid"].all() or report["support_match"] < .95 or report["end_speed"] > .08:
        raise ValueError(f"Route failed physical verification in {path}")
    ref = {k: torch.tensor(raw[k][idx], dtype=torch.float32) for k in ("qpos", "qvel", "feet", "command")}
    ref["contact"] = torch.from_numpy(raw["load"][idx] >= 6.)
    for name in ("action", "motor", "qpos", "qvel"):
        key = name if name in ("action", "motor") else "pd_"+name
        ref[key] = torch.tensor(pd[name], dtype=torch.float32)
    geometry = (cfg["rise"], cfg["run"], cfg["steps"])
    return dict(source=str(source), course=cfg["course"], level=cfg["level"], geometry=geometry,
                plan=tuple(cfg["plan"]) if not cfg["course"] else geometry, split=split,
                valid=torch.from_numpy(pd["valid"]), exact_replay=report["exact_replay"], **ref), report


def pack(paths, output, validation, test):
    if output.exists() or validation & test or not (validation | test) <= {p.name for p in paths}:
        raise ValueError("Invalid output or holdout selection")
    routes, reports = [], []
    for path in paths:
        split = 2 if path.name in test else 1 if path.name in validation else 0
        route, metrics = record(path, split)
        routes.append(route)
        reports.append(dict(clip=len(routes)-1, split=split, **metrics))
    data = TrackerData(routes, "cpu")
    if set(data.split.tolist()) != {0, 1, 2}:
        raise ValueError("Expected train, validation and test routes")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.with_suffix(".json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    tmp = output.with_suffix(".partial")
    torch.save(dict(format=FORMAT, routes=routes), tmp)
    tmp.rename(output)
    print("Verified tracker labels per split:", torch.bincount(data.split[data.valid]).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pd", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", nargs="+", default=["flat10"])
    parser.add_argument("--test", nargs="+", default=["flat11"])
    opts = parser.parse_args()
    pack(opts.pd, opts.output, set(opts.validation), set(opts.test))
