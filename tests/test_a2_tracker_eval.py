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
