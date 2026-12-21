# Copyright (c) 2026-2027 zh
"""内容：在同一张全地形图及同初态上对照 V3、V5 和漏扫一帧的 V5。

用法：
    PYTHONPATH=. python tests/test_a2_v5_terrain.py <V3权重> <V5权重> --out <结果目录>
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from src.tasks.locomotion.go2_supermimic.mdp import a2_perception
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import VELOCITY_HEADING
from src.tasks.locomotion.go2_supermimic.rl.a2_flat_evaluation import PairedStart
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor
from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback

N = 64
CASES = {"rough_mid": (1, 7), "rough_max": (1, 13), "down_4cm": (3, 0), "up_20cm_33": (2, 9),
         "down_20cm_33": (3, 9), "down_20cm_42": (3, 10), "down_20cm_24": (3, 11),
         "down_20cm_8": (3, 12), "down_20cm_40": (3, 13), "up_20cm_40": (2, 13)}
POINTCLOUD = a2_perception.pointcloud_map


def missed_scan(hits, valid, base_pos, yaw, stamp):
    # 在前足接近首阶时使本次 10 Hz 扫描丢失全部回波。
    valid = valid & ((stamp - 1.4).abs() > .001)[:, None]
    return POINTCLOUD(hits, valid, base_pos, yaw, stamp)


@torch.inference_mode()
def evaluate(checkpoint, old_actor, label, pair):
    size = len(CASES) * N
    env, policy = make_playback("Unitree-A2-SuperMimic-Course", checkpoint_file=checkpoint,
                                num_envs=size, device="cuda:0", evaluation_seed=17)
    try:
        a = env.adapter
        c = a.terrain_curriculum
        c.set_flat_specialist(False)
        routes = torch.tensor(list(CASES.values()), device=a.device).repeat_interleave(N, 0)
        c.set_route(*routes.unbind(1))
        assert c.heights[0] == .04 and c.heights[9:] == (.20,) * 5
        a.set_play_commands((.5, 0., 0.))
        torch.manual_seed(101)
        obs = env.reset()
        pair.capture(a, a.get_state(), obs, "eth" if label == "v3" else "actor")
        alive = torch.ones(size, device=a.device, dtype=torch.bool)
        ok, fall, strict, fast, stall = [torch.zeros_like(alive) for _ in range(5)]
        count = torch.zeros_like(alive, dtype=torch.long)
        tested = torch.zeros_like(alive)
        for i in range(round(a.cfg.env.episode_length_s / a.step_dt)):
            action = old_actor(obs["history"]) if label == "v3" else policy(obs)
            obs, _, term, trunc, info = env.step(action)
            state = info["final_state"]
            if i == 69:
                tested = alive.clone()
                stamp = state.memory[:, a.task.map_memory.stop - 1]
                expected = 1.3 if label == "lost_scan" else 1.4
                torch.testing.assert_close(stamp[alive], torch.full_like(stamp[alive], expected), atol=1e-5, rtol=0.)
            count += alive
            ok |= alive & a.last_course_success
            strict |= alive & c.last_strict_success
            fall |= alive & term
            stall |= alive & c.last_stalled
            fast |= alive & ((a.task.tracking_velocity(state)[:, 0] > 1.) |
                             (state.physical[:, VELOCITY_HEADING.stop - 1] < -1.))
            alive &= ~(term | trunc)
            if not alive.any():
                break
        assert tested.view(-1, N).any(1).all()
        report = {}
        for i, name in enumerate(CASES):
            rows = slice(i*N, (i+1)*N)
            flags = dict(success=ok, strict=strict, controlled=strict & ~fast, fall=fall, stall=stall)
            case = {key: int(value[rows].sum()) for key, value in flags.items()}
            case.update(episodes=N, at_scan=int(tested[rows].sum()), duration_s=float(count[rows].float().mean() * a.step_dt))
            report[name] = case
            print("RESULT", label, name, case)
        return report
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old = checkpoint_actor(torch.load(args.source, map_location="cpu", weights_only=False))[0].cuda()
    pair = PairedStart()
    results = {}
    for label in ("v3", "v5", "lost_scan"):
        sensor = missed_scan if label == "lost_scan" else POINTCLOUD
        with patch.object(a2_perception, "pointcloud_map", sensor):
            results[label] = evaluate(args.candidate, old, label, pair)
        (args.out / f"{label}.json").write_text(json.dumps(results[label], indent=2, allow_nan=False))
    for name in ("rough_mid", "rough_max", "down_20cm_33", "down_20cm_42", "down_20cm_24", "down_20cm_8"):
        for before, after in (("v3", "v5"), ("v5", "lost_scan")):
            ref, candidate = results[before][name], results[after][name]
            assert candidate["success"] >= ref["success"] - .1*N, (name, before, after, "success")
            assert candidate["fall"] <= ref["fall"] + .1*N, (name, before, after, "fall")
    print("PASS: rough terrain and 20cm descent regression")
