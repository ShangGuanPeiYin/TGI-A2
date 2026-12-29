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


def test_pd_starts_match_course_restore_and_exclude_practice(monkeypatch):
    from agents.supermimic.interfaces import TaskState
    from src.tasks.locomotion.a2_visual import motor
    from src.tasks.locomotion.a2_visual.environment import Environment
    from src.tasks.locomotion.a2_visual.task import BRANCH, CLIP, COURSE, PRACTICE, Task
    from src.tasks.locomotion.go2_supermimic.mdp.state_spec import CONTEXT_FRICTION, CONTEXT_ORIGIN

    env = Environment.__new__(Environment)
    env.device = torch.device("cpu")
    env.training = env.practice = True
    env.ids = torch.arange(8)
    env.branch = env.ids // 4
    env.terrain_rows = torch.arange(3)
    env.origins = torch.zeros(3, 3)
    task = env.task = Task.__new__(Task)
    task.spec = SimpleNamespace(history_length=5, observation_dim=45)
    task.surface = SimpleNamespace(layouts=torch.tensor([[0., 0., .2], [2., .1, .3], [3., .12, .28]]))
    sim_data = SimpleNamespace(qpos=torch.zeros(8, 19), qvel=torch.zeros(8, 18),
                               ctrl=torch.zeros(8, 12), qacc_warmstart=torch.zeros(8, 18), time=torch.zeros(8))
    calls = []
    sim = SimpleNamespace(data=sim_data, forward=lambda: calls.append("forward"),
                          sense=lambda: calls.append("sense"))
    env.raw = SimpleNamespace(episode_length_buf=torch.zeros(8, dtype=torch.long),
                              scene={"robot": None}, sim=sim)
    env.state = TaskState.from_flat(torch.zeros(8, 1300), (130, 1041, 3, 126))
    env.state.memory[:, BRANCH] = env.branch
    env.history = torch.zeros(8, 5, 45)
    env.rows = torch.tensor([0, 1, 2, 1, 1, 1, 1, 1])
    # 模拟四个同几何候选，依次为有效、扰动、已失败及远离梯面的窗口。
    initial = env.state.index(slice(0, 4)).detached_clone()
    initial.memory[:, CLIP] = initial.memory[:, COURSE] = 1
    initial.memory[:, task.motor_slot] = .5
    initial.memory[:, 0] = .75
    initial.context[:, CONTEXT_ORIGIN.start] = .15
    initial.context[:, CONTEXT_FRICTION] = .6
    m = task.route(initial)
    m[:, M.COUNT:M.TREAD+1] = task.surface.layouts[1]
    m[:, M.EDGE], m[:, M.CLOCK] = .15, 45
    m[2, M.FAIL] = 1
    initial.physical[3, 70] = 4.
    physics = {k: torch.ones_like(v[:4]) for k, v in vars(sim_data).items()}
    physics["qpos"][:, 0] = torch.arange(4.)
    data = dict(clip=torch.ones(4, dtype=torch.long), course=torch.ones(4, dtype=torch.long),
                widths=initial.widths, initial=initial.data, mode=torch.tensor([0, 1, 0, 0]),
                histories=task.actor_proprioception(initial)[:, None].repeat(1, 5, 1), physics=physics)
    env.training = False
    with pytest.raises(ValueError):
        env.attach_pd_windows(data)
    env.training = True
    env.attach_pd_windows(data)
    assert env.pd_starts.counts.tolist() == [0, 1, 0]
    env.samples = {k: v.clone() for k, v in env.practice_fields().items()}
    env.samples["row"] = torch.tensor([-1, 1, 2, -1, 1, 1, 1, 1])
    monkeypatch.setattr(torch, "rand", lambda *args, **kw: torch.tensor([.1, .149, .01, .2, .0, .15, .349, .35]))
    monkeypatch.setattr(motor, "restore_motors", lambda _, queue: calls.append(queue.clone()))
    env.revisit(env.ids)
    flag = env.state.memory[:, PRACTICE]
    assert flag.tolist() == [0, 2, 1, 0, 2, 1, 1, 0]
    assert torch.equal(task.branch(env.state), env.branch)
    assert env.raw.episode_length_buf.tolist() == [0, 45, 0, 0, 45, 0, 0, 0]
    assert torch.equal(env.history[4], data["histories"][0])
    assert torch.equal(sim_data.qpos[4], physics["qpos"][0])
    assert torch.equal(calls[0][4], initial.memory[0, task.motor_slot])
    assert calls[1:] == ["forward", "sense"]
    assert initial.memory[0, BRANCH] == 0 and initial.memory[0, PRACTICE] == 0
    c = Curriculum(8, torch.ones(4, 12, dtype=torch.bool))
    c.record(env.ids, torch.ones_like(env.ids), torch.zeros_like(env.ids), flag == 0, flag > 0)
    assert c.counts[:, 1].tolist() == [1, 0]
    data["histories"][0, -1, 0] = float("nan")
    with pytest.raises(ValueError, match="history"):
        env.attach_pd_windows(data)
