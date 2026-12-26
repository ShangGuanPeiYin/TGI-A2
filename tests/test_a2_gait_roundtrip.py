# Copyright (c) 2026-2027 zh
"""原梯返回和历史观测的坐标等价性、过棱梯度与步态门槛。"""

from types import SimpleNamespace

import pytest
import torch

from agents.supermimic.interfaces import append_history
from src.tasks.locomotion.a2_stairs.environment import Task
from src.tasks.locomotion.a2_stairs.route import M, Phase, command, rewards
from src.tasks.locomotion.a2_stairs.terrain import COURSES, Curriculum
from src.tasks.locomotion.go2_supermimic.config.robots import config_for_robot
from src.tasks.locomotion.go2_supermimic.mdp.a2_route import route_observation
from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_DIM, ELAPSED_TIME
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_imagination import mirror_history


def example(stairs=False):
    cfg = config_for_robot("a2")
    cfg.terrain.tgi = True
    cfg.experiment.actor_phase = cfg.experiment.route_tracking = cfg.experiment.eth_residual = True
    task = Task(cfg, torch.zeros(12), torch.tensor([[-2., 2.]]*12), None)
    task.tgi_geometry = SimpleNamespace(base_clearance=lambda _: torch.ones(1))
    p = torch.zeros(1, 130)
    p[:, 0], p[:, 3], p[:, 4], p[:, 125], p[:, -1] = .4, -1., .25, 1., .4
    p[:, 60:70:3] = -.368
    p[:, 93:97], p[:, 99:109:3] = 1., -100.
    layout = torch.tensor([[float(stairs), .2, .2]])
    state = task.start(p, torch.zeros(1, task.spec.context_dim), layout, torch.tensor([[.25, .18]]))
    return task, state


def test_return_matches_rotated_v6_without_history_reset():
    task, state = example()
    assert state.context.shape[1] == 127 and task.spec.privileged_dim == 252
    m = task.route(state)
    m[:, M.PHASE], m[:, M.ORIGIN], m[:, M.CLOCK] = Phase.PLATFORM, 0., 182
    assert command(m, torch.tensor([2.945])).item() == pytest.approx(.16)
    m[:, M.PHASE], m[:, M.HELD] = Phase.STOP, 24
    state.command.zero_()
    state.physical[:, 70:73] = torch.tensor([3.03, .06, .08])
    state.physical[:, 4] = 0.
    history = task.observe(state)[:, None].repeat(1, 5, 1)
    assert history.shape == (1, 5, 259)
    assert not history[..., 42:47].any()
    new = task.advance(state, torch.zeros(1, 12), state.physical)
    assert task.route(new)[0, M.PHASE] == Phase.RETURN
    assert new.memory[0, ELAPSED_TIME].item() == pytest.approx(183*task.dt)
    updated = append_history(history, task.observe(new))
    torch.testing.assert_close(updated[:, :-1], history[:, 1:])
    torch.testing.assert_close(updated[0, -1, 42:45], torch.tensor([-.18, 0., 0.]))
    phase = 2*torch.pi*torch.tensor(.1)
    torch.testing.assert_close(updated[0, -1, 45:47], torch.stack((phase.sin(), phase.cos())))
    rotated = new.detached_clone()
    rotated.physical[:, 72] += torch.pi
    rotated.physical[:, 71] *= -1
    rotated.context[:, CONTEXT_DIM] *= -1
    torch.testing.assert_close(updated[:, -1, 47:50], route_observation(rotated, reverse_course=True))
    torch.testing.assert_close(mirror_history(mirror_history(updated)), updated)


@pytest.mark.parametrize("sign", (1, -1))
def test_sliding_fails_to_earn_progress(sign):
    task, state = example()
    if sign < 0:
        task.route(state)[:, M.PHASE] = Phase.EXIT
    state.command[:, 0] = state.physical[:, 4] = sign*.20
    action = torch.zeros(1, 12)
    after = state.detached_clone()
    p = after.physical
    p[:, 70] += sign*.004
    p[:, 85:93:2] = sign*.20
    sliding = rewards(task, state, action, after)
    assert sum(sliding.values()) < 0
    p[:, 85:93:2] = 0.
    p[:, 93], p[:, 60], p[:, 85] = 0., -.32, sign*.35
    walking = rewards(task, state, action, after)
    assert sum(walking.values()) > 0
    assert walking["progress"] > sliding["progress"]
    p[:, 70] = 0.
    assert rewards(task, state, action, after)["progress"] == 0
    p[:, 70] = -sign*.004
    assert rewards(task, state, action, after)["progress"].item() == pytest.approx(-task.dt)


@pytest.mark.parametrize("sign", (1, -1))
def test_crossing_needs_support_and_clearance(sign):
    task, state = example(stairs=True)
    if sign < 0:
        task.route(state)[:, M.PHASE] = Phase.DOWN
        state.command[:, 0] = -.25
    action = torch.zeros(1, 12)
    state.physical[:, 58] = -.02*sign
    state.physical[:, 61:70:3] = -.1
    after = state.detached_clone()
    p = after.physical
    p[:, 70], p[:, 58] = .005*sign, .015*sign
    p[:, 93], p[:, 60], p[:, 85] = 0., -.22, sign*.45
    after.data.requires_grad_()
    edge = rewards(task, state, action, after)["edge"]
    assert edge > 0
    derivative, = torch.autograd.grad(edge.sum(), after.data)
    assert derivative[0, 60] > 0
    assert rewards(task, after, action, state)["edge"] + edge <= 0
    unsupported = after.detached_clone()
    unsupported.physical[:, 93:97] = 0.
    terms = rewards(task, state, action, unsupported)
    assert terms["edge"] == terms["progress"] == 0


def test_gate_demands_both_gaits_and_hardest_flight():
    for stage in range(len(COURSES)):
        weights = Curriculum(stage).weights("cpu")
        assert weights.sum().item() == pytest.approx(1.)
        assert weights[0] >= .2
    c = Curriculum(1)
    for hardest, walking in ((6, True), (7, False), (7, True), (7, True)):
        assert c.stage == 1
        c.check(21, 24, hardest_success=hardest, hardest_episodes=8, gait_ok=walking)
    assert c.stage == 2
    with pytest.raises(ValueError):
        c.check(23, 24, hardest_success=4, hardest_episodes=8)


def test_brake_hysteresis_keeps_original_acceptance_window():
    task, state = example()
    m = task.route(state)
    m[:, M.PHASE], m[:, M.ORIGIN] = Phase.PLATFORM, 0.
    action = torch.zeros(1, 12)

    def drive(previous, distance, velocity):
        physical = previous.physical.clone()
        physical[:, 70], physical[:, 4] = distance, velocity
        return task.advance(previous, action, physical)

    state = drive(state, 3.001, .16)
    assert task.route(state)[0, M.PHASE] == Phase.STOP
    assert state.command[0, 0].item() == pytest.approx(.16)
    state = drive(state, 3.041, .16)
    assert state.command[0, 0] == 0
    state = drive(state, 3.038, .06)
    assert state.command[0, 0] == 0
    for distance, velocity, expected in ((2.999, .0, .16), (3.004, .14, .16),
                                        (3.041, .10, .0), (3.251, .0, -.16),
                                        (3.23, -.12, -.16), (3.20, -.12, .0)):
        state = drive(state, distance, velocity)
        assert state.command[0, 0].item() == pytest.approx(expected)
        assert task.route(state)[0, M.HELD] == 0
    state = drive(state, 2.999, .0)
    for tick in range(1, 26):
        state = drive(state, 3., .0)
        assert task.route(state)[0, M.HELD] == tick
        if tick < 25:
            assert state.command[0, 0] == 0
    assert task.route(state)[0, M.PHASE] == Phase.RETURN
    assert state.command[0, 0].item() == pytest.approx(-.18)
