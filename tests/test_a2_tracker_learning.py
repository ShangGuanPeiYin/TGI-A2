# Copyright (c) 2026-2027 zh
"""独立运动跟踪器：无未来泄漏、纯动作监督、整轨留出与可复现训练。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.locomotion.a2_visual.tracker import MotionTracker, imitation_step, labels, measure, mixed_order
from src.tasks.locomotion.a2_visual.tracker_course import TrackerCourse, Visits, eligible_groups, rollout
from src.tasks.locomotion.a2_visual.tracker_training import Session


@pytest.fixture
def data():
    torch.manual_seed(102)
    n = 18
    split = torch.arange(3).repeat_interleave(n//3)
    ds = SimpleNamespace(history=torch.randn(n, 10, 42), reference=torch.randn(n, 10, 49),
                         action=torch.randn(n, 12), valid=torch.ones(n, dtype=torch.bool),
                         course=torch.zeros(n, dtype=torch.long), level=torch.zeros(n, dtype=torch.long),
                         clip=split.clone(), tick=torch.arange(n) % (n//3), split=split)
    ds.valid[1] = False
    ds.action[1] = torch.nan
    return ds


@pytest.fixture
def args():
    return SimpleNamespace(device="cpu", batch_size=2, epochs=2, round_epochs=1, rounds=1,
                           labels_per_round=4, lr=.0003, num_envs=4, smoke=False, validate=False,
                           mpc=None, save_interval=50)


def test_reference_history_and_full_actions(data):
    policy = MotionTracker()
    h = data.history.clone().requires_grad_()
    r = data.reference.clone().requires_grad_()
    latent = policy.encode(r)
    assert latent.shape == (len(h), 32) and latent.abs().max() <= 1
    action = policy(h, r)
    assert action.shape == (len(h), 12)
    torch.testing.assert_close(action, policy.decode(h, latent))
    action.square().mean().backward()
    assert (h.grad.abs().sum(2) > 0).all() and (r.grad.abs().sum(2) > 0).all()
    assert r.grad[:, -1, 33:45].abs().sum() > 0 and r.grad[:, -1, 45:].abs().sum() > 0
    assert all(p.grad is not None and p.grad.norm() > 0 for p in policy.parameters())
    with torch.no_grad():
        policy.decoder.network[-1].weight.zero_()
        policy.decoder.network[-1].bias.fill_(2.)
    torch.testing.assert_close(policy(h, r), torch.full_like(action, 2.))
    with pytest.raises(ValueError):
        policy(h[:, :5], r)
    with pytest.raises(ValueError):
        policy(h, r[..., :33])


def test_only_verified_targets_and_huber(data):
    assert eligible_groups(data) == {(0, 0)}
    train = labels(data, 0, [(0, 0)])
    assert len(train[0]) == 5 and torch.isfinite(train[2]).all()
    assert torch.equal(train[2], data.action[[0, 2, 3, 4, 5]])
    policy = MotionTracker()
    optimizer = torch.optim.Adam(policy.parameters())
    loss = torch.nn.functional.huber_loss(policy(*train[:2]), train[2])
    terms = imitation_step(policy, optimizer, train)
    torch.testing.assert_close(terms[0], loss.detach())
    assert terms[1] > 0
    val = labels(data, 1, [(0, 0)])
    result = measure(policy, val, 4)
    assert result["labels"] == 6
    assert result["mae_rad"] == pytest.approx(float((policy(*val[:2])-val[2]).detach().abs().mean()*.25))
    data.split[0] = 2
    with pytest.raises(ValueError, match="split boundary"):
        eligible_groups(data)


@pytest.mark.parametrize(("interval", "cursor_at_save"), [(4, (4, 1, 2)), (6, (6, 1, 5))])
def test_recover_mid_epoch_without_repeating_updates(tmp_path, data, args, interval, cursor_at_save):
    first = Session(data, {"identity": "fixture"}, args, 623001, tmp_path)
    args.save_interval = interval
    first.fit(first.course.groups())
    assert first.step == 6
    resumed = Session(data, {"identity": "fixture"}, args, 623001, tmp_path)
    resumed.resume(tmp_path/"latest.pt")
    assert (resumed.step, resumed.epoch, resumed.cursor) == cursor_at_save
    resumed.fit(resumed.course.groups())
    assert resumed.step == 6
    for x, y in zip(first.policy.parameters(), resumed.policy.parameters(), strict=True):
        assert torch.equal(x, y)
    with pytest.raises(ValueError, match="full checkpoint"):
        resumed.resume(tmp_path/f"model_{interval}.pt")
    with pytest.raises(ValueError, match="identical data"):
        Session(data, {"identity": "changed"}, args, 623001, tmp_path).resume(tmp_path/"latest.pt")


def _report(course, level, passed=100, stop=100, distinct=100):
    return dict(course=course, level=level, success=passed, total=100, stop=stop, final_stop=100,
                distinct_initial_conditions=distinct)


def test_natural_curriculum_requires_both_directions_and_distinct_starts():
    groups = {(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0), (3, 1)}
    course = TrackerCourse(groups)
    for report in (_report(0, 0, 97), _report(0, 0, stop=94), _report(0, 0, distinct=99)):
        course.update([report])
        assert course.groups() == [(0, 0)]
    course.update([_report(0, 0, 98, 95)])
    assert course.groups() == [(0, 0), (1, 0), (2, 0)]
    course.update([_report(0, 0), _report(1, 0, 95), _report(2, 0, 94)])
    assert course.groups() == [(0, 0), (1, 1), (2, 0)]
    course.update([_report(0, 0), _report(1, 1), _report(2, 0)])
    assert course.groups() == [(0, 0), (1, 1), (2, 1), (3, 0)]
    course.update([_report(0, 0), _report(1, 1, 64), _report(2, 1), _report(3, 0, 80)])
    assert course.groups() == [(0, 0), (1, 0), (2, 1), (3, 0)]


def _snapshot(clip, i):
    n = len(clip)
    ref = torch.zeros(n, 10, 49)
    ref[:, 0, :12] = float(i)
    qpos = torch.full((n, 19), float(i))
    qpos[:, 1] += torch.arange(n)
    return dict(clip=clip, tick=torch.full_like(clip, i), qpos=qpos,
                qvel=torch.zeros(n, 18), motor=torch.zeros(n, 36), loaded=torch.ones(n, 4, dtype=torch.bool),
                history=torch.full((n, 10, 42), float(i)),
                reference=ref, active=torch.tensor([True, True, False, False]))


def test_relabel_states_are_pre_action_and_active():
    visits = Visits(8, "cpu", 8)
    for i in range(4):
        current = _snapshot(torch.tensor([0, 0, 1, 2]), i)
        visits(current)
        current["qpos"].fill_(-1.)
        current["history"].fill_(-1.)

    def verify(clip, tick, qpos, qvel, motor, loaded):
        assert loaded.shape == (4,) and loaded.dtype == np.bool_ and loaded.all()
        assert clip == 0 and np.all(qpos[7:] == tick) and qvel.shape == (18,) and motor.shape == (36,)
        return None if tick % 2 else np.full(12, tick)

    rows, stats = visits.validated(verify, {0}, 0, 0)
    assert stats["tried"] == 8 and len(rows["action"]) == 4
    assert torch.equal(rows["action"][:, 0], rows["history"][:, 0, 0])
    with pytest.raises(ValueError, match="held-out"):
        visits.validated(verify, {1}, 0, 0)


@pytest.mark.parametrize("smoke", [False, True])
def test_two_stages_keep_splits_separate(tmp_path, data, args, smoke):
    args.smoke = smoke
    seen = []

    class FakeSimulator:
        def evaluate(self, policy, course, level, *, clip_id, observer, max_steps, seed):
            assert not policy.training and clip_id.unique().numel() == 1
            split = int(clip_id[0])
            assert bool(observer) == (split == 0)
            seen.append((split, seed))
            if observer is not None:
                observer(_snapshot(clip_id, 1))
                observer(_snapshot(clip_id, 2))
            return _report(course, level, distinct=4)

    sim = FakeSimulator()
    run = Session(data, {"identity": "fixture"}, args, 623001, tmp_path)
    run.closed_loop(sim, lambda c, t, *_: np.ones(12) if t == 1 else None)
    assert [split for split, _ in seen] == [1, 0, 1, 1 if smoke else 2]
    assert len({seed for _, seed in seen}) == 4
    assert len(run.corrections[0]["action"]) == 2 and len(run.training_set([(0, 0)])[0]) == 7
    assert run.step == 6+3 and run.course.groups() == [(0, 0)]
    results = json.loads((tmp_path/"result.json").read_text())
    assert [1, 0] in results["missing_data"]
    assert results["event"] == ("smoke_validation" if smoke else "held_out_test")
    run.verify()
    with pytest.raises(ValueError, match="held-out"):
        rollout(sim, run.policy, data, (0, 0), 2, 4, 0, observer=object())


@pytest.mark.parametrize("interrupted_before", [0, 2])
def test_resume_at_stage_boundary_or_before_test(tmp_path, data, args, interrupted_before):
    class Interrupted(Exception):
        pass

    class Simulation:
        def __init__(self, stop):
            self.stop = stop
            self.seen = []

        def evaluate(self, policy, course, level, *, clip_id, observer, max_steps, seed):
            split = int(clip_id[0])
            self.seen.append(split)
            if split == self.stop:
                raise Interrupted
            if observer is not None:
                observer(_snapshot(clip_id, 1))
            return _report(course, level, distinct=4)

    def relabel(*args):
        return np.zeros(12)

    expected = Session(data, {"id": 1}, args, 123, tmp_path)
    expected.closed_loop(Simulation(None), relabel)
    interrupted = Session(data, {"id": 1}, args, 123, tmp_path)
    with pytest.raises(Interrupted):
        interrupted.closed_loop(Simulation(interrupted_before), relabel)
    out = tmp_path/"resume"
    out.mkdir()
    recovered = Session(data, {"id": 1}, args, 123, out)
    recovered.resume(tmp_path/"latest.pt")
    sim = Simulation(None)
    recovered.closed_loop(sim, relabel)
    recovered.verify()
    assert sim.seen == ([0, 1, 2] if interrupted_before == 0 else [2])
    assert recovered.step == expected.step
    assert recovered.course.mastered == expected.course.mastered
    for x, y in zip(expected.policy.parameters(), recovered.policy.parameters(), strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize(("nominal", "verified"), [(7445, 7), (7445, 2048), (512, 0), (36, 1), (8, 218)])
def test_mixed_batches_keep_nominal_and_bound_reuse(nominal, verified):
    order, count = mixed_order(nominal, verified, 122)
    assert count == min(nominal//3, verified*4)
    original = torch.randperm(nominal, generator=torch.Generator().manual_seed(122))
    assert torch.equal(order[order < nominal], original)
    if count:
        repeated = torch.bincount(order[order >= nominal]-nominal, minlength=verified)
        assert repeated.max() <= 4 and repeated.max()-repeated.min() <= 1
    for chunk in order.split(128):
        assert int((chunk >= nominal).sum()) <= 32


def test_candidates_are_stratified_distinct_and_filtered():
    visits = Visits(16, "cpu", 4)
    clip = torch.zeros(32, dtype=torch.long)
    x = _snapshot(clip, 44)
    x["active"] = torch.ones(32, dtype=torch.bool)
    x["reference"][:10, 0, 24] = .016
    x["reference"][10:17, 1, 45] = 1.
    x["reference"][30:, 0, 24] = .03
    visits(x)
    visits(x)
    verified, stats = visits.validated(lambda *_: np.zeros(12), {0}, 0, 0)
    assert stats["boundary"]["tried"] == 8
    assert stats["switch"]["tried"] == 4
    assert stats["uniform"]["tried"] == 4
    assert stats["accepted_ticks"]["at_40_79"] == 16
    assert len(verified["qpos"].unique(dim=0)) == 16
    assert verified["reference"][:, 0, 24].max() < .025
    fresh, _ = visits.validated(lambda *_: np.zeros(12), {0}, 0, 0, [verified])
    assert not set(fresh["qpos"][:, 1].tolist()) & set(verified["qpos"][:, 1].tolist())


def test_mixed_mid_epoch_resume_and_loss_accounting(tmp_path, data, args):
    args.batch_size, args.save_interval = 4, 1
    train = Session(data, {"id": 3}, args, 55, tmp_path)
    train.stage = 1
    train.corrections = [dict(course=0, level=0, history=data.history[:1], reference=data.reference[:1],
                              action=torch.full((1, 12), 2.))]
    old = train.save

    def save_first():
        if train.step == 1:
            old()

    train.save = save_first
    train.fit([(0, 0)])
    recovered = Session(data, {"id": 3}, args, 55, tmp_path)
    recovered.resume(tmp_path/"latest.pt")
    assert recovered.cursor == 4 and recovered.sums[3] > 0
    recovered.fit([(0, 0)])
    for x, y in zip(train.policy.parameters(), recovered.policy.parameters(), strict=True):
        assert torch.equal(x, y)
    records = [json.loads(s) for s in (tmp_path/"metrics.jsonl").read_text().splitlines()]
    for row in (records[0], records[2]):
        assert row["nominal"] == 5 and row["corrected"] == 1
        assert row["corrected_huber"] > 0
        assert row["train_huber"] == pytest.approx((row["nominal_huber"]*5 + row["corrected_huber"])/6)
