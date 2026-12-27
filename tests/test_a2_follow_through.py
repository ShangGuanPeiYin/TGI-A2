# Copyright (c) 2026-2027 zh
"""回归首足确认后的跟进势差，运行 python -m pytest tests/test_a2_follow_through.py。"""

from types import SimpleNamespace

import pytest
import torch

from agents.supermimic.interfaces import TaskState
from src.tasks.locomotion.a2_stairs.environment import Task
from src.tasks.locomotion.a2_stairs.route import Failure, M, Phase, initial, rewards


TASK = SimpleNamespace(route=Task.route, dt=.02, default_joint_pos=torch.zeros(12),
                       joint_limits=torch.tensor([[-3., 3.]] * 12))


def stance(*, count=3, confirmed=1, rise=.17, tread=.24):
    # 世界零点放在首级前棱。第 0 足为先行足，另外三足在楼下。
    p = torch.zeros(1, 130)
    p[:, 0], p[:, 3], p[:, -1] = .4, -1., .4
    p[:, 58:70:3] = torch.tensor([.08, -.175, -.65, -.62])
    p[:, 60:70:3] = -.368
    p[:, 60] += rise
    p[:, 93:97], p[:, 99:109:3] = 1., -100.
    route = initial(torch.tensor([[count, rise, tread]]), torch.tensor([[.25, .18]]), .02)
    route[:, M.PHASE], route[:, M.UP] = Phase.UP, confirmed
    state = TaskState(p, torch.zeros(1, 66), torch.tensor([[.25, 0., 0.]]), torch.zeros(1, 127))
    Task.route(state).copy_(route)
    state.context[:, 16] = route[:, M.EDGE]
    return state


def moved(s, x, z, *, touching=False, foot=1):
    new = s.detached_clone()
    p = new.physical
    p[:, 58+3*foot], p[:, 60+3*foot] = x, z - .368
    p[:, 93+foot], p[:, 99+3*foot] = float(touching), -100. * touching
    return new


def scores(s, t):
    return rewards(TASK, s, torch.zeros(1, 12), t)


@pytest.mark.parametrize("rise,tread,x", [(.15, .26, -.103), (.17, .24, -.175), (.20, .20, -.15)])
@pytest.mark.parametrize("foot", [0, 1, 2, 3])
def test_lift_at_zero_body_progress_and_support_compression(rise, tread, x, foot):
    s = moved(stance(rise=rise, tread=tread), x, -.020, touching=True, foot=foot)
    next_s = moved(s, x, -.019, touching=True, foot=foot)
    next_s.data.requires_grad_()
    r = scores(s, next_s)
    assert r["step"] == r["progress"] == 0
    assert 0 < r["edge"] < .001
    grad, = torch.autograd.grad(r["edge"].sum(), next_s.data)
    assert torch.isfinite(grad).all() and grad[0, 60+3*foot] > 0
    # 只有未确认区间的原跨棱反馈时，相同的足底抬升没有梯度。
    Task.route(s)[:, M.UP] = 0
    baseline = scores(s, next_s)["edge"]
    grad, = torch.autograd.grad(baseline.sum(), next_s.data)
    assert baseline == 0 and grad[0, 60+3*foot] == 0


@pytest.mark.parametrize("touching", [True, False])
def test_horizontal_drag_and_idle_do_not_earn_credit(touching):
    s = stance()
    drag = moved(s, -.01, 0., touching=touching)
    drag.physical[:, 87] = .25
    r = scores(s, drag)
    assert r["edge"] <= 1e-8 and r["slip"] < 0
    assert scores(s, s)["edge"].abs() < 1e-8
    landed = moved(s, .005, .17, touching=True)
    slide = moved(landed, .05, .17, touching=True)
    assert scores(landed, slide)["edge"] <= 1e-8


def test_airborne_credit_is_partial_and_closed_loops_cannot_accumulate():
    s = stance()
    raised = moved(s, -.16, .16)
    airborne = moved(s, .06, .20)
    landed = moved(s, .06, .17, touching=True)
    up = scores(s, raised)["edge"]
    across = scores(raised, airborne)["edge"]
    assert up > 0 and across > 0 and up + across <= .020001
    assert scores(airborne, airborne)["edge"].abs() < 1e-8
    assert scores(airborne, landed)["step"] == 0
    assert scores(airborne, landed)["edge"].abs() < 1e-8
    # 一次来回和多轮来回都不能从接触切换或抬腿再放下中获益。
    cycle = [s, raised, airborne, landed, airborne, raised, s]
    r = torch.cat([scores(a, b)["edge"] for a, b in zip(cycle, cycle[1:])])
    assert r.repeat(100).sum() <= 0
    assert (r * .99**torch.arange(len(r))).sum() <= 0
    assert scores(landed, s)["edge"] < 0


@pytest.mark.parametrize("blocker", ["unsupported", "leg", "under", "terminal"])
def test_no_positive_credit_without_clean_support(blocker):
    s = stance()
    t = moved(s, -.11, .11)
    if blocker == "unsupported":
        t.physical[:, 93:97] = 0.
    elif blocker == "leg":
        t.physical[:, 121] = 5.
    elif blocker == "under":
        t.physical[:, 60] -= .05
    else:
        Task.route(t)[:, M.FAIL] = Failure.STALL
    assert scores(s, t)["edge"] <= 0


def test_newly_confirmed_step_and_future_steps_do_not_pay_early():
    s = stance(confirmed=0)
    t = moved(s, -.16, .12)
    Task.route(t)[:, M.UP] = 1
    assert scores(s, t)["step"] == .25 and scores(s, t)["edge"] == 0
    assert scores(t, t)["edge"].abs() < 1e-8
    # 第一阶已满，第二阶尚未确认。抬高同一只脚不能预领下一阶的跟进势差。
    u = moved(t, .08, .17, touching=True)
    v = moved(u, .08, .25)
    assert scores(u, v)["edge"] == 0
    Task.route(u)[:, M.UP] = 2
    Task.route(v)[:, M.UP] = 2
    assert scores(u, v)["edge"] > 0


def test_only_confirmed_levels_contribute_on_long_flight():
    s = stance(count=40, confirmed=40, rise=.20, tread=.20)
    below = moved(s, 39*.20-.10, 39*.20, touching=True, foot=2)
    above = moved(below, 39*.20+.06, 40*.20, touching=True, foot=2)
    assert 0 < scores(below, above)["edge"] <= .04
    assert scores(above, below)["edge"] + scores(below, above)["edge"] <= 0
    outside = moved(s, -.31, .10)
    assert scores(moved(s, -.31, 0.), outside)["edge"] == 0


def test_left_right_symmetry_and_reverse_unaffected():
    s = stance()
    t = moved(s, -.11, .11)
    # 将先行足换到右边，左前足执行完全相同的动作。
    left = moved(moved(s, .08, .17, touching=True), -.175, 0., touching=True, foot=0)
    right = moved(left, -.11, .11, foot=0)
    torch.testing.assert_close(scores(s, t)["edge"], scores(left, right)["edge"])
    for state in (s, t):
        Task.route(state)[:, M.PHASE] = Phase.DOWN
        state.command[:, 0] = -.18
    original = scores(s, t)["edge"]
    Task.route(s)[:, M.UP] = 0
    torch.testing.assert_close(scores(s, t)["edge"], original)
