# Copyright (c) 2026-2027 zh
"""真实接触窗口的时钟、测试区隔离与局部重置回归。"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from src.tasks.locomotion.a2_stairs.route import M, Phase
from src.tasks.locomotion.a2_visual import motor
from src.tasks.locomotion.a2_visual.environment import Environment
from src.tasks.locomotion.a2_visual.expert import ExpertBank
from tools.a2_visual_pd_windows import HORIZON, PARTS, WARM, candidates, servo_inputs


def test_partial_reset_preserves_other_motor_and_physics():
    qpos = np.tile([0., 0., .45, 1., 0., 0., 0.] + [0., .7, -1.41]*4, (25, 1))
    data = dict(course=0, level=0, geometry=[0., 0., 0.], time=np.arange(25)*.02, qpos=qpos,
                qvel=np.zeros((25, 18)), feet=np.zeros((25, 4, 3)), contact=np.ones((25, 4), bool),
                command=np.zeros((25, 3)))
    env = Environment(2, "cpu", 623004, bank=ExpertBank([data], "cpu"), training=False, courses=(0,))
    try:
        env.reset()
        action = torch.linspace(-.3, .3, 24).reshape(2, 12)
        assert not env.step(action)[2].any()
        snap = deepcopy(env.snapshot())
        expected = [env.step(action)[0].data[1].clone() for _ in range(3)]
        env.resume(snap)
        robot = env.raw.scene["robot"]
        queue = motor.read_motors(robot)
        assert queue[1].abs().max() > 0
        env.reset(torch.tensor([0]))
        assert not motor.read_motors(robot)[0].any()
        assert not env.raw.sim.data.ctrl[0].any()
        assert torch.equal(motor.read_motors(robot)[1], queue[1])
        for key, tensor in snap["physics"].items():
            assert torch.equal(getattr(env.raw.sim.data, key)[1], tensor[1]), key
        for baseline in expected:
            assert torch.equal(env.step(action)[0].data[1], baseline)
    finally:
        env.close()


def test_equivalent_pd_uses_delayed_motor_queue_and_all_substeps(tmp_path):
    ticks = torch.tensor([13, 17])
    samples = np.broadcast_to(np.arange(400, dtype=np.float32)[:, None], (400, 12))
    qpos = np.zeros((400, 19), dtype=np.float32)
    qvel = np.zeros((400, 18), dtype=np.float32)
    qpos[:, 7:], qvel[:, 6:] = 1.5, 2.
    np.savez(tmp_path/"raw.npz", qpos=qpos, qvel=qvel, sent=samples, torque=samples-3.)
    servo = SimpleNamespace(kp=4., kd=.5, scale=.2)
    task = SimpleNamespace(default_joint_pos=torch.ones(12), tgi_geometry=servo)
    queue, actions = servo_inputs(task, [tmp_path], torch.tensor([0, 0]), ticks)
    for i, t in enumerate(ticks.tolist()):
        j = 10*t
        assert torch.equal(queue[i].view(3, 12)[:, 0], torch.tensor([j-2, j-1, j-4]))
        target = .5 + (torch.arange(-1, WARM+HORIZON)*10 + j + 4.5 + 1.)/4
        torch.testing.assert_close(actions[:, i], target[:, None].expand(-1, 12)/.2)


def test_identical_first_step_geometry_is_held_out_across_lengths():
    # L8 与 E3 的 L7、L11 都是 20 cm × 20 cm，级数不同也不能使用重合的起步。
    n, length = 3, 500
    trace = torch.zeros(length, n, len(M))
    trace[:, 0, M.PHASE] = Phase.UP
    trace[:, 1, M.PHASE] = Phase.DOWN
    trace[:200, 2, M.PHASE] = Phase.UP
    trace[200:300, 2, M.PHASE] = Phase.PLATFORM
    trace[300:, 2, M.PHASE] = Phase.DOWN
    replay = dict(course=torch.tensor([1, 2, 3]), level=torch.full((3,), 8),
                  ends=torch.full((3,), length), trace=trace)
    bank = SimpleNamespace(geometry=torch.tensor([[.2, .2, 10.]]*n),
                           feet=torch.zeros(n, length, 4, 3),
                           contact=torch.zeros(n, length, 4, dtype=torch.bool))
    for i in (0, 2):
        for t, leg, step in [(50, 0, 1), (58, 1, 1), (90, 2, 1), (160, 3, 2)]:
            bank.feet[i, t, leg] = torch.tensor([.2*step-.1, 0., .2*step+.032])
            bank.contact[i, t, leg] = True
    for i in (1, 2):
        for t, leg, step in [(350, 2, 9), (390, 0, 9), (465, 3, 8)]:
            bank.feet[i, t, leg] = torch.tensor([.2*step-.1, 0., .2*step+.032])
            bank.contact[i, t, leg] = True
    samples, excluded = candidates(bank, replay, 8 % PARTS)
    assert excluded[0] == [(39, 56), (79, 96)]
    assert excluded[1] == [(379, 396), (339, 356)]
    assert excluded[2] == excluded[0]+excluded[1]
    assert set(c for c, _, _ in samples) == {0, 1, 2}
    for c, t, _ in samples:
        for lo, hi in excluded[c]:
            assert t-WARM-1 > hi or t+HORIZON < lo


def test_touch_check_requires_all_held_out_ticks():
    import pytest
    from tools.a2_visual_touch_check import touches

    bank = SimpleNamespace(geometry=torch.tensor([[.2, .2, 3.], [.2, .2, 3.]]),
                           feet=torch.zeros(2, 100, 4, 3),
                           contact=torch.zeros(2, 100, 4, dtype=torch.bool))
    for i, order in enumerate(((1, 3), (2, 0))):
        for j, leg in enumerate(order):
            t = 30 + 40*j
            bank.feet[i, t, leg] = torch.tensor([.1+i*.2, 0., .232+i*.2])
            bank.contact[i, t, leg] = True
    args = (bank, torch.tensor([0, 1, 0, 1]), torch.tensor([1, 2, 1, 2]), torch.tensor([0, 0, 1, 1]))
    blocks = {0: [(19, 36), (59, 76)], 1: [(19, 36), (59, 76)]}
    times, legs, target = touches(*args, blocks)
    assert times.tolist() == [30, 30, 70, 70]
    assert legs.tolist() == [1, 2, 3, 0]
    assert target.tolist() == [1, 2, 1, 2]
    blocks[1][1] = (59, 75)
    with pytest.raises(ValueError, match="Missing independent"):
        touches(*args, blocks)
