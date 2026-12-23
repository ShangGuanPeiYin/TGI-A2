# Copyright (c) 2026-2027 zh
"""TGI 续训制动、第二级样本边界和价值迁移契约。"""

from dataclasses import asdict
from types import SimpleNamespace

import torch
from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import Critic
from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import stall_features, stall_step
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_transfer import (
    StallInput, StepTwoSeeds, migrate_stall_input,
)
from src.tasks.locomotion.go2_supermimic.rl.eth_policy import EthBase, EthRouteActor


def test_reverse_brake_only_on_sustained_rise():
    spec = AlgorithmSpec(130, 80, 12, 259, 267, 127, 371, 3, "a2_route")
    actor = EthRouteActor(spec, SuperMimicConfig(), EthBase(), 0.)
    actor.set_v2_progress(1000, v3=True)
    actor.set_cadence_control(True, True)
    actor.reverse_course, actor.reverse_residual, actor.pace_mix = True, .28, 1.
    history = torch.zeros(7, 5, 259)
    history[:, :, 42] = -.20
    history[:, :, 3] = -.72
    history[:, :, 5] = -.69
    history[:, :, 1] = -1.
    history[0, :, 42] = .20
    history[1, :, 3] = 0.
    history[2, -1, 1] = .3
    history[3, -3, 1] = 0.
    history[4, :, 3] = -.60
    history[5, -2, 42] = .2
    brake = actor.reverse_brake(history)
    assert (brake[[0, 1, 2, 3, 5]] == 0.).all()
    assert 0. < brake[4] < brake[6] == 1.
    before = actor(history)
    actor.pitch_brake = True
    after = actor(history)
    assert torch.equal(before[brake == 0], after[brake == 0])
    assert actor.residual_fraction(history)[6] == .28
    frame = history[:, -1]
    delta = actor._route_frame(frame, 1., brake) - actor._route_frame(frame, 1.)
    torch.testing.assert_close(delta[:, 42], .07 * brake)
    assert not delta[:, :42].any() and not delta[:, 43:].any()
    torch.testing.assert_close(torch.jit.script(actor)(history.flatten(1)), after)


def test_two_remaining_features_and_refresh():
    mem = torch.tensor([[1., 1., 0.], [1.04, 1., 75.], [1., 1., 150.]])
    torch.testing.assert_close(stall_features(mem, .02), torch.tensor([[1., 1.], [.5, .5], [0., 1.]]))
    progress = torch.tensor([1.09])
    anchor, ticks, _ = stall_step(torch.ones(1), torch.tensor([149.]), progress,
                                  torch.tensor([200]), torch.ones(1), .02, reverse=True)
    assert torch.equal(stall_features(torch.stack((progress, anchor, ticks), 1), .02), torch.ones(1, 2))


def test_critic_adam_migration_and_new_columns_train():
    old = Critic(265, [32, 16])
    adam = torch.optim.Adam(old.parameters())
    x = torch.randn(64, 267)
    old(x[:, :-2]).square().mean().backward()
    adam.step()
    new = Critic(267, [32, 16])
    new.net.network[0] = StallInput(new.net.network[0])
    data = dict(critic=old.state_dict(), learner={"critic": adam.state_dict()}, spec={"privileged_dim": 265})
    moments = {k: v.clone() for k, v in data["learner"]["critic"]["state"][0].items()}
    migrate_stall_input(data, 267)
    migrate_stall_input(data, 267)
    new.load_state_dict(data["critic"])
    opt = torch.optim.Adam(new.parameters())
    opt.load_state_dict(data["learner"]["critic"])
    assert torch.equal(old(x[:, :-2].contiguous()), new(x))
    for name, val in opt.state_dict()["state"][0].items():
        if name == "step":
            assert torch.equal(val, moments[name])
        else:
            assert torch.equal(val[:, :-2], moments[name]) and not val[:, -2:].any()
    first = new.net.network[0].weight
    assert not first[:, -2:].any()
    new(x).sum().backward()
    opt.step()
    assert first[:, -2:].abs().sum() > 0. and torch.isfinite(first).all()


def test_second_step_only_and_reset():
    r = SimpleNamespace(num_envs=6, clock=0, device="cpu", capacity=40, done=torch.zeros(40, 6))
    picker = StepTwoSeeds(r)
    c = SimpleNamespace(rises=torch.tensor([.20, .16, .19, .20, .15, .20]), levels=torch.arange(6),
                        family_ids=torch.tensor([2, 2, 2, 3, 2, 2]), route_segment=torch.tensor([2, 3, 2, 2, 3, 2]),
                        route_valid=torch.ones(6, dtype=torch.bool))
    first = torch.ones(6, dtype=torch.bool)
    done = torch.tensor([0, 0, 0, 0, 0, 1], dtype=torch.bool)
    picker.record(c, first, done, ~first)
    assert picker.tags[0].tolist() == [2, -1, 1, 0, 1, 1]
    picker.age.fill_(32)
    picker.record(c, first, done, ~first)
    assert picker.tags[0].tolist() == [1, -33, 1, 0, 1, 1]
    picker.record(c, ~first, done, first)
    assert not picker.age.any()
    for _ in range(5):
        picker.record(c, first, done, first)
    assert picker.tags[0, 0] == 1
    picker.record(c, first, done, ~first)
    assert picker.tags[0, 0] == 1


def test_seed_quota_ring_and_history_boundary():
    r = SimpleNamespace(num_envs=48, clock=101, device="cpu", capacity=8, policy_size=3, done=torch.zeros(8, 48))
    picker = StepTwoSeeds(r)
    picker.tags.fill_(1)
    picker.tags[:, 32:] = 0
    picker.tags[97 % 8, :8] = 2  # 已失效
    picker.tags[99 % 8, 8:12] = 2
    picker.tags[100 % 8, 12:16] = -24
    rows = torch.arange(48)
    absolute = torch.full_like(rows, 98)
    result, times = picker(rows.clone(), absolute.clone())
    assert torch.equal(result[4:], rows[4:]) and torch.equal(times[4:], absolute[4:])
    assert ((result[:3] >= 8) & (result[:3] < 12)).all() and (times[:3] == 99).all()
    assert 12 <= result[3] < 16 and 98 <= times[3] <= 100
    picker.tags.fill_(1)
    no_candidate = picker(rows.clone(), absolute.clone())
    assert torch.equal(no_candidate[0], rows) and torch.equal(no_candidate[1], absolute)


def test_stair_tracking_factor():
    from src.tasks.locomotion.go2_supermimic.mdp.a2_course import stair_tracking_factor

    active = torch.tensor([True, True, True, False, False, False, True, True, True])
    command = torch.tensor([.25, -.20, .25, .3, .5, .6, -.15, .25, -.2])
    elapsed = torch.tensor([.64, .64, .24, 2., 2., 2., 2., .64, .64])
    speed = torch.tensor([0., 0., 0., 0., 0., 0., 0., .25, .18], requires_grad=True)
    scale = stair_tracking_factor(active, command, elapsed, speed)
    torch.testing.assert_close(scale[:2], torch.full((2,), 2. / 27.))
    assert scale[2:].eq(1.).all()
    scale.sum().backward()
    assert speed.grad[:2].gt(0).all() and speed.grad[2:].eq(0).all()


def test_reverse_relief_ramp():
    from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor

    spec = AlgorithmSpec(130, 80, 12, 259, 267, 127, 371, 3, "a2_route")
    actor = EthRouteActor(spec, SuperMimicConfig(), EthBase(), 0.)
    actor.set_v2_progress(1000, v3=True)
    actor.set_cadence_control(True, True)
    actor.reverse_course, actor.reverse_residual = True, .28
    h = torch.zeros(6, 5, 259)
    h[:, :, 42] = -.2
    h[:5, :, -101:-1] = 1.
    h[:3, 0, -201] = torch.tensor([.20, .045, .20])
    h[2, :, 42] = .25
    h[4, :, 3] = -.5
    original = actor.residual_fraction(h)
    actor.set_reverse_relief(0)
    assert torch.equal(original, actor.residual_fraction(h))
    actor.set_reverse_relief(750)
    torch.testing.assert_close(actor.residual_fraction(h)[0, 0], torch.tensor(.465))
    snapshot = dict(spec=asdict(spec), config=asdict(SuperMimicConfig(schedule_start=1)),
                    actor=actor.state_dict(), a2_v3=True, a2_v4=True, a2_v5=True, a2_v5_full=True, a2_v6=True,
                    reverse_residual=.28, reverse_relief_extra=actor.reverse_relief_extra)
    restored, _ = checkpoint_actor(snapshot)
    assert torch.equal(restored.residual_fraction(h), actor.residual_fraction(h))
    assert torch.equal(restored(h), actor(h))
    del snapshot["reverse_relief_extra"]
    legacy, _ = checkpoint_actor(snapshot)
    assert torch.equal(legacy.residual_fraction(h), original)
    actor.set_reverse_relief(1500)
    torch.testing.assert_close(actor.residual_fraction(h).flatten(),
                               torch.tensor([.65, .465*.53, 1., .0168, .28, .28]))


def test_tgi_promotion_only_on_transition():
    from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import PACED_PATH, ReverseSchedule

    schedule = ReverseSchedule("cpu", 25, posture=True, trot=True, tgi=True)
    schedule.stage = [PACED_PATH.index(row) for row in (22, 21)]
    schedule.update([[28, 28], [32, 23]])
    assert schedule.targets() == [8, 21]
    schedule.update([[24, 32], [24, 25]])
    assert schedule.targets() == [8, 21]
    schedule.update([[24, 24], [25, 24]])
    assert schedule.targets() == [23, 22]
    schedule.stage = [PACED_PATH.index(row) for row in (7, 13)]
    schedule.update([[32, 32], [32, 32]])
    assert schedule.targets() == [7, 13]
    schedule.update([[26, 25], [25, 26]])
    assert schedule.streak == [0, 0]
