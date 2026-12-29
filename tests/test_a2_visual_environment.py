# Copyright (c) 2026-2027 zh
"""双分支采样、薄板几何与控制时钟的无权重回归。"""

from types import SimpleNamespace

import pytest
import torch

from src.tasks.locomotion.a2_stairs.route import M, Phase, advance, initial
from src.tasks.locomotion.a2_visual.course import Curriculum
from src.tasks.locomotion.a2_visual.motor import ALPHA, tick
from src.tasks.locomotion.a2_visual.perception import CELLS, RollingMap, lidar
from src.tasks.locomotion.a2_visual.scene import Flight, StairGeometry, Surface
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import ELAPSED_TIME


def test_branch_allocation_and_independent_progress():
    bank = torch.ones((4, 12), dtype=torch.bool)
    bank[2, 1] = False
    c = Curriculum(4096, bank)
    ids = torch.arange(4096)
    course, level = c.assignment(ids)
    assert torch.bincount(course + 4*c.branch).tolist() == [512, 615, 614, 307]*2
    natural = course != 3
    for _ in range(2):
        c.record(ids, course, level, natural, natural)
        assert c.counts[0].tolist() == [512, 615, 614, 0]
        c.promote()
    assert c.levels == [1, 1, 0, 0] and c.period == 0
    course, level = c.assignment(ids)
    c.record(ids, course, level, natural, course != 1)
    c.promote()
    assert c.levels == [1, 0, 0, 0]
    with pytest.raises(ValueError):
        Curriculum(8, bank, levels=(0, 0, 1, 0))


def test_open_slab_underside_gap_and_landing():
    flight = Flight(.20, .20, 40)
    surface = Surface(SimpleNamespace(origins=torch.zeros(1, 1, 3), rows=1, flights=[flight]))
    geometry = StairGeometry.__new__(StairGeometry)
    geometry.surface = surface
    xyz = torch.tensor([[[.1, 0., .18], [.1, 0., .21], [.1, .42, .195],
                         [.20, 0., .30], [9., 0., 8.1]]])
    gap, norm = geometry._field(xyz)
    torch.testing.assert_close(gap, torch.tensor([[.01, .01, .02, .09, .10]]))
    assert norm[0, :, 2].tolist() == [-1., 1., 0., -1., 1.]
    torch.testing.assert_close(surface.height_unchecked(xyz[..., :2]), torch.tensor([[.2, .2, 0., .4, 8.]]))


def test_motor_delay():
    queue = torch.zeros(1, 3, 12)
    for expected in (0., 0., ALPHA, 1-(1-ALPHA)**2):
        queue = tick(queue, torch.ones(1, 12))
        torch.testing.assert_close(queue[:, 2], torch.full((1, 12), expected))


def test_delayed_map_does_not_refresh_unknown_cells():
    task = RollingMap()
    task.device = 'cpu'
    memory = torch.zeros(1, task.setup_lidar(19))
    memory[:, task.cache] = -1.
    pending = memory[:, task.map_memory]
    pending[:, :CELLS] = lidar.UNKNOWN
    pending[:, 3] = -.4
    memory[:, ELAPSED_TIME] = .02
    task.deliver(memory)
    cache = memory[:, task.cache]
    assert cache[0, 3] == -1
    memory[:, ELAPSED_TIME] = .04
    task.deliver(memory)
    assert cache[0, 3] == -.4
    pending[0, 3] = lidar.UNKNOWN
    for t in (.1, .4):
        pending[0, -1] = t
        memory[:, ELAPSED_TIME] = t+.04
        task.deliver(memory)
        assert cache[0, CELLS+3] == (0 if t == .1 else -1)


def test_full_route_requires_both_stops():
    m = initial(torch.tensor([[40., .2, .2]]), torch.tensor([[.25, .22]]), .02)

    def move(x, level):
        nonlocal m
        p = torch.zeros(1, 130)
        p[:, 0], p[:, 3], p[:, 70], p[:, -1] = .4, -1., x, level*.2+.4
        p[:, 58:70].view(1, 4, 3)[:, :, 2] = -.368
        p[:, 93:97], p[:, 99:109:3] = 1, -100
        m = advance(m, p, torch.zeros(1, 3), .02, torch.ones(1), half_width=.4,
                    foot_margin=.032, stop_at_exit=True)
        assert m[0, M.FAIL] == 0

    for k in range(1, 41):
        move(-4.+.2*k, k)
    for _ in range(25):
        move(7.2, 40)
    assert m[0, M.PHASE] == Phase.STOP
    move(7.2, 40)
    assert m[0, M.PHASE] == Phase.RETURN
    for k in reversed(range(40)):
        move(-4.+.2*k, k)
    for _ in range(24):
        move(-7., 0)
    assert m[0, M.PHASE] == Phase.EXIT
    move(-7., 0)
    assert m[0, M.PHASE] == Phase.SUCCESS
