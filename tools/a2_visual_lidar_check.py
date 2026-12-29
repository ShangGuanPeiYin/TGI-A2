# Copyright (c) 2026-2027 zh
"""将 L11 的真实专家位姿输入学生传感器，比较仿真和想象的扫描、延迟与可见性。"""

import argparse
import json

import torch
import warp as wp

from src.tasks.locomotion.a2_visual.environment import Environment
from src.tasks.locomotion.a2_visual.expert import ExpertBank
from src.tasks.locomotion.a2_visual.perception import lidar
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import ELAPSED_TIME


@torch.no_grad()
def check(env, bank, row):
    task = env.task
    env.reset()
    clip = env.rows[row]
    feet = bank.feet[clip, :bank.lengths[clip], 2:]
    contact = bank.contact[clip, :len(feet), 2:]
    start = (bank.command[clip, :len(feet), 0] < 0).nonzero()[0].item()

    def first(condition):
        return start + condition[start:].any(1).nonzero()[0].item()

    cross = first(feet[..., 0] < 7.8)
    drop = first(feet[..., 2] < 8.012)
    hit = first((feet[..., 2] < 7.95) & contact)
    # 从越棱前 5.5 秒的整扫描拍冷启，窗口大于地图有效期。
    start = max(0, (cross//5-55)*5)
    state = env.state
    state.memory[:, task.cache] = -1
    state.memory[:, task.map_memory] = -1
    imagined = state.detached_clone()
    samples = []
    for t in range(start, hit+15):
        pose = bank.qpos[env.rows, t].clone()
        pose[:, :3] += env.origins[env.terrain_rows[env.rows]]
        sim = env.raw.sim
        sim.data.qpos[:] = pose
        sim.data.qvel[:] = bank.qvel[env.rows, t]
        sim.forward()
        sim.sense()
        physical = task.read_physical(env.raw)
        for sample in (state, imagined):
            sample.physical.copy_(physical)
            sample.command.copy_(bank.command[env.rows, t])
            sample.memory[:, ELAPSED_TIME] = t*.02
            task.deliver(sample.memory)
        task.capture_lidar(env.raw, state, slice(None))
        imagined = task.imagine_lidar(imagined)
        torch.testing.assert_close(state.memory[:, task.map_memory], imagined.memory[:, task.map_memory],
                                   atol=1.e-5, rtol=0.)
        image = task.map_tensor(state)
        error = (image-task.map_tensor(imagined)).abs().max()
        grid = -task.grid[0] if state.command[row, 0] < 0 else task.grid[0]
        world = task.local_xyz(state)[row, :2]+lidar.yaw_transform(grid, task.yaw(state)[row])
        x, y = world.reshape(lidar.NX, lidar.NY, 2).unbind(-1)
        h = image[row, 0]+pose[row, 2]
        vis = image[row, 1].bool() & (y.abs() < .35)
        top = vis & ((h-8).abs() < .015) & ((x-7.85).abs() < .08)
        lower = vis & ((h-7.8).abs() < .015) & ((x-7.7).abs() < .1)
        sensor = env.raw.scene["a2_lidar"]
        ids = wp.to_torch(sensor._ray_geomid)[row, 310:].long()
        blocked = ((ids >= 0) & ~task.terrain_geom[ids.clamp_min(0)]).sum()
        samples.append([t, top.sum().item(), lower.sum().item(), blocked.item(), error.item()])
    both = [s[0] for s in samples if s[1] and s[2]]
    result = dict(course=env.course[row].item(), dt=.02, cross=cross, drop=drop, hit=hit,
                  first_visible=both[0] if both else None, max_error=max(s[-1] for s in samples),
                  columns=["tick", "top_cells", "lower_cells", "rear_blocked", "max_error"], samples=samples)
    print(json.dumps(result))
    if result["max_error"] > 1.e-5 or not both or both[0] >= cross:
        raise RuntimeError("Check rolling map consistency or visibility before rear foot crossing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True)
    bank = ExpertBank.load(parser.parse_args().bank, "cpu")
    env = Environment(4, "cpu", 123, bank=bank, courses=(2, 3), levels=(1, 11, 11, 11))
    try:
        for row in (0, 1):
            check(env, bank, row)
    finally:
        env.close()


if __name__ == "__main__":
    main()
