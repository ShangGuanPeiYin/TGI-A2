# Copyright (c) 2026-2027 zh
"""原梯往返的边界、独立验收与真实 MjLab/想象更新契约。"""

from itertools import product
import math
import os
from pathlib import Path

import pytest
import torch

from src.tasks.locomotion.a2_stairs.evaluation import SPEEDS, verdict
from src.tasks.locomotion.a2_stairs.route import M, Failure, Phase, advance, command, initial
from src.tasks.locomotion.a2_stairs.terrain import Curriculum, FLIGHTS, TARGET


@pytest.fixture(scope="module")
def source():
    """依赖外部真实权重，A2_TGI_SOURCE 可指定本地历史 V6 TGI 文件。"""
    path = Path(os.environ.get("A2_TGI_SOURCE",
        "logs/a2_tgi_260k_20261221/a2_supermimic/2026-12-23_11-19-58_239852_a2_tgi_reverse/model_227250.pt"))
    assert path.is_file(), "Set A2_TGI_SOURCE to the historical ETH V6 TGI checkpoint"
    return path


@pytest.fixture(params=("v6", "v5"))
def transfer_paths(request, source):
    """两条迁移路径都必须可以完成更新、独立部署及断点续训。"""
    if request.param == "v6":
        return source, None
    path = Path(os.environ.get("A2_V5_SOURCE",
        "logs/a2_v5_mixed_20261216/a2_supermimic/2026-12-16_16-45-13_562235_full_terrain_v5/model_110000.pt"))
    assert path.is_file(), "Set A2_V5_SOURCE to the historical full V5 checkpoint"
    return path, source


def start():
    return initial(torch.tensor([[40., .2, .2]]), torch.tensor([[.25, .2]]), .02)


def frame(x, level, speed=.25):
    p = torch.zeros(1, 130)
    p[:, 0], p[:, 3], p[:, 4], p[:, 70], p[:, -1] = .4, -1., speed, x, level*.2+.4
    p[:, 58:70].view(1, 4, 3)[:, :, 2] = -.368
    p[:, 93:97] = 1
    p[:, 99:109:3] = -100
    return p


def step(m, p):
    return advance(m, p, torch.zeros(1, 3), .02, torch.ones(1))


def test_retrace_same_staircase():
    slabs = TARGET.slabs()
    assert len(slabs) == 40 and slabs[-1][2] == 8.
    assert slabs[-1][0]-slabs[0][0] == pytest.approx(7.8)
    m = start()
    for level in range(1, 41):
        m = step(m, frame(-4.+level*.2, level))
        assert m[0, M.UP] == level
    assert m[0, M.PHASE] == Phase.PLATFORM
    m = step(m, frame(6.99, 40))
    assert m[0, M.PHASE] == Phase.PLATFORM
    m = step(m, frame(7., 40))
    assert m[0, M.PHASE] == Phase.STOP
    assert command(m, torch.tensor([7.])) == 0
    assert command(m, torch.tensor([7.]), previous=torch.tensor([.16])) > 0
    assert command(m, torch.tensor([7.05]), previous=torch.tensor([.16])) == 0
    for _ in range(24):
        m = step(m, frame(7., 40, 0.))
    assert m[0, M.PHASE] == Phase.STOP
    m = step(m, frame(7., 40, 0.))
    assert command(m, torch.tensor([7.])) < 0
    assert m[0, M.BEST] == 0
    for level in reversed(range(40)):
        m = step(m, frame(-4.+level*.2, level, -.2))
        assert m[0, M.DOWN] == 40-level
    assert m[0, M.PHASE] == Phase.EXIT
    assert m[0, M.FAIL] == 0
    m = step(m, frame(-6.99, 0, -.2))
    assert m[0, M.PHASE] == Phase.EXIT
    assert step(m, frame(-7., 0, -.2))[0, M.PHASE] == Phase.SUCCESS


def test_no_skip_or_timeout_loopholes():
    m = start()
    assert step(m, frame(-3.6, 2))[0, M.FAIL] == Failure.SKIP
    p = frame(-5.9, 0)
    p[:, 72] = math.pi
    assert step(m, p)[0, M.FAIL] == Failure.HEADING
    m[:, M.IDLE] = 149
    assert step(m, frame(-5.9, 0))[0, M.FAIL] == Failure.STALL
    m[:, M.PHASE] = Phase.STOP
    m[:, M.ORIGIN], m[:, M.BRAKE] = 4., 249
    p = frame(7., 40, 0.)
    p[:, 7] = .2
    assert step(m, p)[0, M.FAIL] == Failure.STOP
    m = start()
    m[:, M.CLOCK] = m[:, M.LIMIT]-1
    assert step(m, frame(-5.9, 0))[0, M.FAIL] == Failure.TIME
    m = start()
    p = frame(-5.9, 0)
    p[:, 6] = -1.2
    assert step(m, p)[0, M.FAIL] == Failure.DROP
    m[:, M.LEG_TICKS] = 4
    p[:, 6], p[:, 121] = 0., 50.
    assert step(m, p)[0, M.FAIL] == Failure.LEG


def test_curriculum_and_acceptance():
    c = Curriculum()
    assert c.weights("cpu")[0] == pytest.approx(.8)
    for successes in [26, 25, 26]:
        c.check(successes, 32)
    assert c.stage == 0
    c.check(26, 32)
    assert c.stage == 1
    records = [dict(algorithm="supermimic_tgi", seed=seed, speeds=speeds, episodes=64, success=61,
                    first_stall=0, **{reason.name.lower(): 3*int(reason == Failure.TIME)
                                      for reason in Failure if reason})
               for speeds, seed in product(SPEEDS, range(3))]
    assert verdict(records)
    records[0].update(success=58, time=6)
    records[1].update(success=64, time=0)
    assert not verdict(records)
    records[0]["seed"] = 1
    with pytest.raises(ValueError):
        verdict(records)


def test_cpu_update_and_reload(tmp_path, transfer_paths):
    from src.tasks.locomotion.a2_stairs.environment import Environment
    from src.tasks.locomotion.a2_stairs.learning import Runner, settings
    from dataclasses import replace

    torch.manual_seed(711)
    env = Environment(2, "cpu", 711, flights=(TARGET,))
    try:
        history = env.reset()
        assert history.shape == (2, 5, 259)
        assert torch.allclose(env.state.physical[:, 70], torch.full((2,), -5.9))
        surface = env.task.surface
        points = torch.tensor([[-4., 0.], [-3.8, 0.], [3.8, 0.], [4., 0.], [7., 0.]])
        torch.testing.assert_close(surface.height_unchecked(points), torch.tensor([0., .2, 7.8, 8., 8.]))
        body = torch.cat((points, surface.height_unchecked(points)[:, None]+.01), 1)
        distance, normal = env.task.tgi_geometry._field(body)
        torch.testing.assert_close(distance, torch.full((5,), .01), atol=1e-5, rtol=0)
        assert (normal[:, 2] == 1.).all()
        config = replace(settings(), wm_batch=4, wm_updates=1, imag_batch=4, warmup_iterations=1, critic_warmup_iterations=0)
        source, dynamics = transfer_paths
        learner = Runner(env, 711, config, source=source, dynamics_source=dynamics)
        imagined = learner.learner.imagination
        clearance = torch.zeros(2, requires_grad=True)
        predicted = env.state.detached_clone()
        env.task.route(predicted)[1, M.PHASE] = Phase.SUCCESS
        reward, failure, _, _ = imagined.outcome(env.state, torch.zeros(2, 12), predicted, clearance, history)
        gradient, = torch.autograd.grad(reward.sum(), clearance)
        assert gradient[0] > 0 and gradient[1] == 0 and failure[1] == 1
        from src.tasks.locomotion.a2_stairs.route import rewards
        real = sum(rewards(env.task, env.state, torch.zeros(2, 12), predicted).values())
        torch.testing.assert_close(reward[1], real[1])
        before = [p.detach().clone() for p in learner.actor.parameters()]
        warmup = learner.learn(1)[-1]
        assert warmup["world_model_updates_total"] == 1 and warmup["control_updates_total"] == 0
        assert all(torch.equal(x, y) for x, y in zip(before, learner.actor.parameters()))
        metrics = learner.learn(1)[-1]
        assert all(math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float)))
        assert metrics["control_updates_total"] == 1 and metrics["nonfinite_steps"] == 0
        assert metrics["imagined_steps_total"] == 128 and "velocity_loss" in metrics
        assert "tgi/sym_loss" in metrics and "value/real_return_loss" in metrics
        assert any(not torch.equal(x, y) for x, y in zip(before, learner.actor.parameters()))
        saved = tmp_path/"model.pt"
        learner.predictor.ready.fill_(True)
        learner.save(saved)
        learner.predictor.ready.fill_(False)
        original = env.state.data.clone()
        original_history = env.history.clone()
        action = torch.zeros(2, 12)
        original_clock = env.task.route(env.state)[1, M.CLOCK].item()
        uninterrupted = env.step(action)[0].data
        env.reset()
        restored = Runner(env, 711, config, resume=saved)
        assert restored.source == learner.source
        from src.tasks.locomotion.a2_stairs.transfer import evaluation_actor
        deployed = evaluation_actor(torch.load(saved, weights_only=True), env.device)
        torch.testing.assert_close(deployed(env.history), learner.agent(env.history), rtol=0, atol=0)
        assert restored.predictor.ready and restored.model.foothold_predictor is restored.predictor
        torch.testing.assert_close(env.state.data, original, rtol=0, atol=0)
        torch.testing.assert_close(env.history, original_history, rtol=0, atol=0)
        torch.testing.assert_close(restored.agent(env.history), learner.agent(env.history), rtol=0, atol=0)
        assert restored.real_steps == 64
        resumed = env.step(action)[0].data
        torch.testing.assert_close(resumed, uninterrupted, rtol=1e-5, atol=1e-5)
        env.state.memory[0, -4-len(M)+M.CLOCK] = env.task.route(env.state)[0, M.LIMIT]-1
        final, _, done = env.step(torch.zeros(2, 12))
        assert done.tolist() == [True, False]
        assert env.task.route(final)[0, M.FAIL] == Failure.TIME
        assert env.task.route(env.state)[0, M.CLOCK] == 0
        assert env.task.route(env.state)[1, M.CLOCK] == original_clock + 2
    finally:
        env.close()


def test_resume_training_entry(tmp_path, monkeypatch, transfer_paths):
    from dataclasses import replace
    from src.tasks.locomotion.a2_stairs import learning

    config = replace(learning.settings(), wm_batch=4)
    monkeypatch.setattr(learning, "settings", lambda: config)
    from src.tasks.locomotion.a2_stairs.training import train_main

    args = ["--algorithm", "supermimic_tgi", "--device", "cpu", "--num-envs", "2", "--seed", "316"]
    first, second = tmp_path/"first", tmp_path/"second"
    source, dynamics = transfer_paths
    origin = ["--source", str(source)]
    if dynamics is not None:
        origin += ["--dynamics-source", str(dynamics)]
    train_main(args + origin + ["--max-iterations", "1", "--output", str(first)])
    train_main(args + ["--max-iterations", "2", "--output", str(second), "--resume", str(first/"model_1.pt")])
    state = torch.load(second/"model_2.pt", weights_only=True)
    assert state["source"]["path"] == str(source.resolve()) and state["version"] == (4 if dynamics else 3)
    if dynamics is not None:
        assert state["source"]["dynamics"]["path"] == str(dynamics.resolve())
        assert state["source"]["ema_origin"] == "v5_actor_clone"
    assert state["steps"] == 96
    assert (state["rollout"]["elapsed"] == 48).all()


def test_late_scan_clock_and_reverse_entry():
    from types import SimpleNamespace
    from src.tasks.locomotion.a2_stairs.environment import Task
    from src.tasks.locomotion.a2_stairs.evaluation import first_step
    ticks = torch.arange(3200, 3221)
    snapshot = torch.zeros(21, 320)
    due = Task.scan_due(SimpleNamespace(dt=.02), ticks*.02, None, snapshot)
    assert torch.equal(ticks[due], torch.arange(3200, 3221, 5))
    m = start()
    m[:, M.PHASE] = Phase.RETURN
    m[:, M.UP] = 40
    m[:, M.ORIGIN] = 7.
    m[:, M.BEST] = m[:, M.ANCHOR] = 2.7
    m[:, M.IDLE] = 149
    stuck = step(m, frame(4.3, 40, 0.))
    assert stuck[0, M.FAIL] == Failure.STALL and first_step(stuck).item()


def test_score_gradient_boundary(source):
    from src.tasks.locomotion.a2_stairs.learning import RoundTripImagination
    from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_imagination import mirror_history

    from agents.supermimic.interfaces import AlgorithmSpec
    from src.tasks.locomotion.a2_stairs.transfer import historical_actor
    from src.tasks.locomotion.a2_stairs.learning import settings

    data = torch.load(source, map_location="cpu", weights_only=True)
    actor, _ = historical_actor(data, source, AlgorithmSpec(**data["spec"]), settings())
    history = torch.randn(3, 5, 259, requires_grad=True)
    torch.testing.assert_close(mirror_history(mirror_history(history)), history)
    action, score = RoundTripImagination.sample_action(actor, history, torch.randn(3, 12))
    score.mean().backward()
    assert history.grad is None and actor.actor.network[-1].weight.grad.abs().sum() > 0
    action.sum().backward()
    assert history.grad.abs().sum() > 0


def test_gate_synchronizes_footholds(monkeypatch):
    from types import SimpleNamespace
    from src.tasks.locomotion.a2_stairs import evaluation
    from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import FootholdPredictor
    predictor = FootholdPredictor(torch.zeros(4, 2))
    predictor.ready.fill_(True)
    env = SimpleNamespace(device="cpu", ids=torch.arange(40),
                          task=SimpleNamespace(foothold_predictor=FootholdPredictor(torch.ones(4, 2))))
    inputs = torch.randn(2, 45)
    def probe(e, agent, rows, *, course):
        assert rows[-8:].eq(0).all() and torch.isin(rows[:-8], course).all()
        assert int(course[-1]) == FLIGHTS.index(evaluation.COURSES[2][-1])
        return e.task.foothold_predictor(inputs)

    monkeypatch.setattr(evaluation, "rollout", probe)
    actual = evaluation.gate(env, SimpleNamespace(predictor=predictor, agent=None), 2)
    assert env.task.foothold_predictor.ready
    torch.testing.assert_close(actual, predictor(inputs))


def test_gate_requires_real_swings_in_both_directions():
    from src.tasks.locomotion.a2_stairs.evaluation import FlatGait

    gait = FlatGait(torch.arange(3), .02)
    p = frame(0., 0).repeat(3, 1)
    for sign in (1., -1.):
        vx = torch.full((3,), sign * .2)
        for tick in range(200):
            # 第一行往返抬脚，第二行始终滑行，第三行仅正向抬脚。
            airborne = torch.tensor([True, False, sign > 0]) & (tick % 25 < 10)
            p[:, 93:97] = (~airborne)[:, None].float()
            p[:, 60:70:3] = -.368 + .04 * airborne[:, None]
            gait.add(p, vx, torch.ones(3, dtype=torch.bool))
    assert gait.passes().tolist() == [[True, True], [False, False], [True, False]]
    gait.slip[0] = gait.support[0] * .15
    assert not gait.passes()[0].any()


def test_practice_restores_only_same_lane(monkeypatch):
    from src.tasks.locomotion.a2_stairs.environment import Environment
    from src.tasks.locomotion.go2_supermimic.mdp.a2_perception import supporting_feet
    env = Environment(2, "cpu", 711, flights=FLIGHTS, controlled=True, practice=True)
    try:
        rows = torch.full_like(env.ids, len(FLIGHTS)-1)
        env.reset(rows=rows)
        for _ in range(30):
            env.step(torch.zeros(2, 12))
            if (supporting_feet(env.state.physical)[0].sum() >= 2).item():
                break
        original = {k: v.clone() for k, v in env.practice_fields().items()}
        # 只注入里程碑事件，检查真实仿真张量、历史及未选中行的复制边界。
        previous = env.task.route(env.state).clone()
        current = previous.clone()
        current[:, M.UP] = 1
        env.remember(previous, current, torch.tensor([False, True]))
        assert env.samples["row"].tolist() == [len(FLIGHTS)-1, -1]
        original_next = env.step(torch.zeros(2, 12))[0].data
        env.reset(rows=torch.zeros_like(rows))
        with monkeypatch.context() as patch:
            patch.setattr(torch, "rand", lambda n, **kwargs: torch.zeros(n, **kwargs))
            env.revisit(env.ids)
        assert not env.task.route(env.state)[:, M.CLOCK].any()
        env.reset(rows=rows)
        reset = {k: v.clone() for k, v in env.practice_fields().items()}
        with monkeypatch.context() as patch:
            patch.setattr(torch, "rand", lambda n, **kwargs: torch.zeros(n, **kwargs))
            env.revisit(env.ids)
        for k, v in env.practice_fields().items():
            torch.testing.assert_close(v[0], original[k][0])
            torch.testing.assert_close(v[1], reset[k][1])
        resumed = env.step(torch.zeros(2, 12))[0].data
        torch.testing.assert_close(resumed[0], original_next[0], atol=1e-5, rtol=1e-5)
    finally:
        env.close()

def test_guidance_stop_and_reverse():
    from src.tasks.locomotion.a2_stairs.route import guidance

    m = start()
    m[:, M.PHASE], m[:, M.ORIGIN] = Phase.STOP, 4.
    for x, sign in ((6.999, 1), (7.10, 0), (7.251, -1)):
        p = frame(x, 40, 0.)
        assert command(m, p[:, 70]).sign().item() == sign
        assert step(m, p)[0, M.HELD] == int(sign == 0)
    p[:, 71:73] = .2
    for phase in (Phase.APPROACH, Phase.RETURN):
        m[:, M.PHASE] = phase
        cmd = guidance(m, p, torch.zeros(1, 3))
        assert -.18 <= cmd[0, 1] < 0 and -.45 <= cmd[0, 2] < 0


def test_top_return_spawn_and_static_stratified_lanes():
    from src.tasks.locomotion.a2_stairs.environment import Environment

    with pytest.raises(ValueError, match="training"):
        Environment(2, "cpu", 711, flights=FLIGHTS, training=False, top_return_frac=.2)
    env = Environment(20, "cpu", 711, flights=FLIGHTS, controlled=True, training=True, top_return_frac=.999)
    try:
        env.curriculum.stage = 1
        env.reset()
        weights = env.curriculum.weights("cpu")
        assert int((env.rows == 0).sum()) == 4 and int((env.rows > 0).sum()) == 16
        assert (weights[env.rows] > 0).all()
        route = env.task.route(env.state)
        flat = env.rows == 0
        assert (route[flat, M.PHASE] == Phase.APPROACH).all()
        # 显式指定 rows（门控与终验路径）始终禁用顶台返程出生。
        env.reset(rows=torch.full((20,), len(FLIGHTS) - 1, dtype=torch.long))
        strict_route = env.task.route(env.state)
        assert (strict_route[:, M.PHASE] == Phase.APPROACH).all()
        assert (env.state.command[:, 0] > 0).all()
        # 自动采样时楼梯槽位可按比例从顶台 Phase.RETURN 出生。
        torch.manual_seed(0)
        env.reset()
        route = env.task.route(env.state)
        stair_top = (env.rows > 0) & (route[:, M.PHASE] == Phase.RETURN)
        assert stair_top.sum() >= 14
        assert torch.equal(route[stair_top, M.UP], route[stair_top, M.COUNT])
        assert (env.state.command[stair_top, 0] < 0).all()
        local_z = env.state.physical[stair_top, -1] - env.origins[env.rows[stair_top], 2]
        expected_z = route[stair_top, M.COUNT] * route[stair_top, M.RISE] + .4
        torch.testing.assert_close(local_z, expected_z, atol=.05, rtol=0.)
    finally:
        env.close()


def test_stair_seeds_prioritizes_active_stair_slots():
    from types import SimpleNamespace
    from src.tasks.locomotion.a2_stairs.learning import StairSeeds

    replay = SimpleNamespace(capacity=8, clock=4, policy_size=4, done=torch.zeros(8, 10, dtype=torch.bool))
    seeds = StairSeeds(replay)
    # 仅槽位 7、8、9 在时刻 1、3 处于活跃楼梯状态。
    seeds.tags[1, 7:10] = True
    seeds.tags[3, 7:10] = True
    rows = torch.zeros(16, dtype=torch.long)
    absolute = torch.zeros(16, dtype=torch.long)
    new_rows, new_abs = seeds(rows, absolute)
    assert (new_rows[:8] == 0).all() and (new_abs[:8] == 0).all()
    assert torch.isin(new_rows[8:], torch.tensor([7, 8, 9])).all()
    assert torch.isin(new_abs[8:], torch.tensor([1, 3])).all()
