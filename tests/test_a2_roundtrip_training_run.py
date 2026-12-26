# Copyright (c) 2026-2027 zh
"""往返正式训练验证，仅显式运行。示例见 README 的训练参数，普通测试不执行正式训练。"""

import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def formal(args):
    from src.tasks.locomotion.a2_stairs.training import train_main
    from src.tasks.locomotion.a2_stairs.transfer import validate_checkpoint

    output = train_main(args)
    with (output/"metrics.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
    if record["train_seconds"] < 600.:
        raise RuntimeError("Less than 600 seconds of effective training")
    checkpoint = torch.load(output/f"model_{record['iteration']}.pt", map_location="cpu", weights_only=True)
    validate_checkpoint(checkpoint)
    source = checkpoint["source"]
    snapshot = json.loads((output/"task_config.json").read_text())
    if snapshot["source"] != source:
        raise RuntimeError("Transfer provenance changed during training")
    if snapshot["options"]["dynamics_source"] is not None:
        if (source["actor_origin"] != "v5_actor" or source["ema_origin"] != "v5_actor_clone"
                or source["path"] != str(Path(snapshot["options"]["source"]).resolve())
                or source["dynamics"]["path"] != str(Path(snapshot["options"]["dynamics_source"]).resolve())):
            raise RuntimeError("Unexpected policy or dynamics source")
    if (checkpoint["steps"] != record["steps"] or checkpoint["source"]["iteration"] <= 0
            or checkpoint["learner"]["actor_updates"] != record["control_updates_total"]
            or not all(torch.isfinite(p).all() for key in ("actor", "ema", "world_model", "critic", "predictor")
                       for p in checkpoint[key].values())):
        raise RuntimeError("Invalid final checkpoint")
    if record["nonfinite_steps"] or min(record[name + "_updates_total"] for name in
                                         ("world_model", "control", "critic")) <= 0:
        raise RuntimeError("Missing or nonfinite SuperMimic updates")
    print("PASS training validation", record["iteration"], record["steps"], flush=True)


if __name__ == "__main__":
    formal(sys.argv[1:])
