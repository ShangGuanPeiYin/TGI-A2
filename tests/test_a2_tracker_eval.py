# Copyright (c) 2026-2027 zh
"""自然起步门控、接触顺序、参考时钟和场景隔离。"""

from types import SimpleNamespace

import torch

from src.tasks.locomotion.a2_stairs.route import Failure, M, Phase
from src.tasks.locomotion.a2_visual.course import DOWN, FLAT, UP
from src.tasks.locomotion.a2_visual.environment import physical_config
from src.tasks.locomotion.a2_visual.tracker_eval import Footfalls, RouteCheck, initial_offsets, next_frame


def test_tracker_scene_and_offsets():
    ids = torch.arange(4096)
    bank = SimpleNamespace(geometry=torch.tensor([[0., 0., 0.], [.1, .3, 2.]]))
    for tracker in (True, False):
        cfg, native, *_ = physical_config(bank, ids, 10, noisy=False, tracker=tracker)
        names = {s.name for s in native.scene.sensors}
        assert ("a2_lidar" in names) != tracker
        assert ("tgi_body_contact" in names) != tracker
        assert {"feet_ground_contact", "leg_ground_contact"} <= names
        assert not native.rewards and not native.terminations
        assert cfg.env.num_envs == 4096 and cfg.sim.timestep*cfg.control.decimation == .02
    xy = initial_offsets(ids, 1)
    assert not xy[0].any() and xy.abs().max() <= .01 and len(xy.unique(dim=0)) == len(ids)
    torch.testing.assert_close(xy, initial_offsets(ids, 1))
    assert not torch.equal(xy, initial_offsets(ids, 2))


def test_reference_clock_cannot_stall_or_race():
    bank = SimpleNamespace(lengths=torch.tensor([80]), command=torch.zeros(1, 80, 3))
    clip = torch.zeros(2, dtype=torch.long)
    tick = clip.clone()
    bank.match = lambda _, t, *args: t + torch.tensor([0, 2])
    for i in range(1, 51):
        elapsed = torch.full_like(tick, i)
        assert torch.equal(next_frame(bank, clip, tick, elapsed, FLAT, None, None, None), elapsed)
        tick = next_frame(bank, clip, tick, elapsed, UP, None, None, None)
    assert tick.tolist() == [45, 55]


def test_reloading_must_alternate_move_and_clear_ground():
    x = torch.zeros(3, 4)
    counter = Footfalls(x)
    loaded = torch.ones_like(x, dtype=torch.bool)
    enabled = torch.ones(len(x), dtype=torch.bool)
    counter.update(x, loaded, ~loaded, enabled, 1)
    for pair in ([0, 3], [1, 2]):
        loaded[:, pair] = False
        free = ~loaded
        free[1] = False
        for _ in range(2):
            counter.update(x, loaded, free, enabled, 1)
        x[:2, pair] += .08
        loaded[:] = True
        counter.update(x, loaded, ~loaded, enabled, 1)
    assert counter.passed().tolist() == [True, False, False]


def test_simultaneous_landing_cannot_borrow_swaps_from_other_pair():
    for together, alternating in (([0, 1], [2, 3]), ([2, 3], [0, 1])):
        x = torch.zeros(1, 4)
        counter = Footfalls(x)
        loaded = torch.ones_like(x, dtype=torch.bool)
        enabled = torch.ones(1, dtype=torch.bool)
        counter.update(x, loaded, ~loaded, enabled, 1)
        for group in (together, alternating[:1], alternating[1:], alternating[:1]):
            loaded[:, group] = False
            for _ in range(2):
                counter.update(x, loaded, ~loaded, enabled, 1)
            x[:, group] += .08
            loaded[:] = True
            counter.update(x, loaded, ~loaded, enabled, 1)
        assert counter.landed.all() and counter.swaps.sum() == 2
        assert not counter.passed().any()


def pose(n):
    p = torch.zeros(n, 130)
    p[:, 0], p[:, 3], p[:, -1] = .4, -1., .4
    p[:, 58:70].view(n, 4, 3)[:, :, 2] = -.368
    p[:, 93:97], p[:, 99:109:3] = 1, -100
    return p


def test_both_stops_no_skating_and_no_early_terminal():
    p = pose(2)
    g = RouteCheck(FLAT, torch.tensor([[0., 0., .2]]*2), torch.zeros(2, 3), p,
                   (1., 1.1), torch.tensor([55, 75]))
    p[:, 70] = 1.04
    for _ in range(25):
        g.update(p, torch.ones(2))
    assert not g.stopped.any()
    g.update(p, torch.ones(2))
    assert g.stopped.all()
    p[:, 70] = -.12
    for _ in range(30):
        g.update(p, torch.ones(2))
    assert g.active.tolist() == [False, True]
    p[:, 72] = 1.
    g.update(p, torch.ones(2))
    report = g.report()
    assert report["final_stop"] == 1 and report["success"] == 0
    assert report["failures"]["GAIT"] == report["failures"]["HEADING"] == 1


def test_backward_requires_rear_first_then_front():
    p = pose(2)
    p[:, 70] = .4
    p[:, -1] += .1
    g = RouteCheck(DOWN, torch.tensor([[1., .1, .3]]*2), torch.zeros(2, 3), p,
                   (3., 3.), torch.tensor([100, 100]))
    feet = p[:, 58:70].reshape(2, 4, 3)
    feet[0, :2, 0] = -.5
    feet[0, :2, 2] -= .1
    feet[1, 2:, 0] = -.5
    feet[1, 2:, 2] -= .1
    g.update(p, torch.ones(2))
    assert g.route[:, M.FAIL].tolist() == [Failure.SKIP, Failure.NONE]
    assert g.descended[1].tolist() == [0, 0, 1, 1]
    feet[1, :2] = feet[1, 2:]
    g.update(p, torch.ones(2))
    assert g.descended[1].tolist() == [1, 1, 1, 1]
    assert g.route[1, M.PHASE] == Phase.EXIT


def test_first_touch_waits_only_one_tick_and_uses_first_position():
    # 直接承重、轻触后承重、拖行、超时、重离地、侧碰、停用、离地不足两拍。
    x = torch.zeros(8, 4)
    gate = Footfalls(x)
    on = torch.ones_like(x, dtype=torch.bool)
    off = ~on
    enabled = torch.ones(8, dtype=torch.bool)
    gate.update(x, on, off, enabled, -1)
    gate.update(x, off, off.clone().index_fill_(0, torch.arange(7), True), enabled, -1)
    gate.update(x, off, on, enabled, -1)
    x[:] = -.1
    x[2] = -.01
    loaded, light = off.clone(), on.clone()
    loaded[0] = True
    light[[0, 5]] = False
    gate.update(x, loaded, off, enabled, -1, light=light)
    assert gate.count[:, 1].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    x[2] = -.1
    loaded[:] = True
    loaded[[3, 4]] = False
    enabled[6] = False
    free = off.clone()
    free[4] = True
    gate.update(x, loaded, free, enabled, -1)
    enabled[:] = True
    gate.update(x, ~free, free, enabled, -1)
    for _ in range(3):
        gate.update(x, on, off, enabled, -1)
    assert gate.count[:, 1].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]


def test_contact_side_force_and_stairs_clearance():
    from src.tasks.locomotion.a2_visual.tracker_eval import top_contact

    p = pose(1)
    p[:, 99:109:3] = -3.
    p[:, 97] = 4.
    p[:, 94] = 0.
    assert top_contact(p, torch.tensor([[0., 0., .1, .002]])).tolist() == [[False, False, False, True]]


def test_stable_pass_is_relative_to_matched_expert():
    from src.tasks.locomotion.a2_visual.tracker_sim import Stability

    p = pose(5)
    angle = torch.tensor([50., 25., 25., 25., 25.]).deg2rad()
    p[:, 3] = -angle.cos()
    p[:, 125] = (angle/2).cos()
    p[:, 127] = (angle/2).sin()
    ref = p[:, 125:129].clone()
    ref[1, 2] *= -1
    p[2, 8] = 1.01
    stats = Stability(torch.arange(5))
    support = torch.ones(5, 4, dtype=torch.bool)
    for i in range(3):
        support[3] = False
        support[0] = i == 2
        stats.update(p, support, torch.ones(5, dtype=torch.bool), ref, torch.zeros(5, 3))
    report = stats.report(torch.tensor([True, True, True, True, False]))
    assert report["stable"] == 1
    assert report["longest_unsupported"] == 3
    assert report["unsupported_steps"] == 5


def test_turn_cancels_pending_touch():
    x = torch.zeros(1, 4)
    gate = Footfalls(x)
    on = torch.ones_like(x, dtype=torch.bool)
    enabled = on[:, 0]
    gate.update(x, on, ~on, enabled, 1)
    for _ in range(2):
        gate.update(x, ~on, on, enabled, 1)
    gate.update(x-.1, ~on, ~on, enabled, 1)
    assert gate.pending.all()
    gate.clear(enabled)
    gate.update(x-.1, on, ~on, enabled, -1)
    assert not gate.count.any()


def test_training_rejects_held_out_clips_before_reset():
    import pytest
    from src.tasks.locomotion.a2_visual.tracker_sim import collect

    clip = torch.arange(4)
    bank = SimpleNamespace(lengths=clip+1)
    data = SimpleNamespace(bank=bank, split=clip, starts=clip)
    sim = SimpleNamespace(ids=clip, bank=bank, raw=None)
    with pytest.raises(ValueError, match="training routes"):
        collect(sim, None, data=data, clip_id=clip, start_tick=clip, observer=None)


def test_snapshot_restores_global_ctrl_order_and_motor_queue():
    from src.tasks.locomotion.a2_visual.tracker_sim import restore

    ids = torch.arange(2)
    origin = torch.tensor([[0., 0., 0.], [6., 2., 0.]])
    xy = torch.tensor([[0., 0.], [.01, -.01]])
    acts = [SimpleNamespace(target_ids=torch.arange(i, 12, 3), global_ctrl_ids=torch.arange(4*i, 4*i+4),
                            queue=torch.zeros(2, 3, 4)) for i in range(3)]
    robot = SimpleNamespace(actuators=acts, reset=lambda rows: None)
    scene = type("Scene", (dict,), {"terrain": SimpleNamespace(env_origins=torch.zeros_like(origin))})(robot=robot)
    motor = torch.arange(72.).view(2, 36)
    snap = dict(motor=motor, ctrl=motor[:, -12:], qpos=torch.ones(2, 19), qvel=torch.ones(2, 18),
                time=torch.tensor([2., 4.]), warmstart=torch.ones(2, 18)*2.)
    data = SimpleNamespace(**{k: torch.zeros_like(v) for k, v in snap.items()})
    data.qacc_warmstart = torch.zeros_like(snap["warmstart"])
    sim = SimpleNamespace(data=data, forward=lambda: data.qacc_warmstart.zero_(), sense=lambda: None)
    raw = SimpleNamespace(sim=sim, scene=scene, reset=lambda: None)
    restore(raw, ids, origin, snap, xy)
    for act in acts:
        torch.testing.assert_close(data.ctrl[:, act.global_ctrl_ids], snap["ctrl"][:, act.target_ids])
        torch.testing.assert_close(act.queue, motor.view(2, 3, 12)[:, :, act.target_ids])
    torch.testing.assert_close(data.qpos[:, :2], 1.+origin[:, :2]+xy)
    torch.testing.assert_close(data.qvel, snap["qvel"])
    torch.testing.assert_close(data.qacc_warmstart, snap["warmstart"])
    torch.testing.assert_close(data.time, snap["time"])


def test_light_unloading_preserves_last_support_without_moving_anchor():
    x = torch.zeros(1, 4)
    gate = Footfalls(x)
    on = torch.ones_like(x, dtype=torch.bool)
    enabled = on[:, 0]
    gate.update(x, on, ~on, enabled, 1)
    gate.update(x+.07, ~on, ~on, enabled, 1, light=on)
    for _ in range(2):
        gate.update(x+.07, ~on, on, enabled, 1)
    gate.update(x+.08, on, ~on, enabled, 1)
    assert gate.count.tolist() == [[1, 1, 1, 1]]


def test_synchronous_first_touch_with_different_load_times_is_not_alternating():
    x = torch.zeros(2, 4)
    gate = Footfalls(x)
    on = torch.ones_like(x, dtype=torch.bool)
    enabled = on[:, 0]
    gate.update(x, on, ~on, enabled, 1)
    for _ in range(2):
        gate.update(x, ~on, on, enabled, 1)
    x += .08
    direct = torch.tensor([[True, False]*2, [False, True]*2])
    gate.update(x, direct, ~on, enabled, 1, light=~direct)
    gate.update(x, on, ~on, enabled, 1)
    assert gate.landed.all() and not gate.swaps.any() and not gate.passed().any()


def test_distinct_first_touches_with_same_load_time_are_alternating():
    x = torch.zeros(1, 4)
    gate = Footfalls(x)
    on = torch.ones_like(x, dtype=torch.bool)
    enabled = on[:, 0]
    gate.update(x, on, ~on, enabled, 1)
    for _ in range(2):
        gate.update(x, ~on, on, enabled, 1)
    x += .08
    left = torch.tensor([[True, False]*2])
    gate.update(x, ~on, ~left, enabled, 1, light=left)
    gate.update(x, on, ~on, enabled, 1)
    assert gate.swaps.tolist() == [[1, 1]] and gate.passed().all()
