# Copyright (c) 2026-2027 zh
"""独立运动跟踪器：无未来泄漏、纯动作监督、整轨留出与可复现训练。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.locomotion.a2_visual.tracker import MotionTracker, ResponseHead, imitation_step, labels, measure, mixed_order
from src.tasks.locomotion.a2_visual.tracker_course import (
    STRIDE, CollectionPlan, TrackerCourse, Visits, eligible_groups, event_codes, rank, rollout,
)
from src.tasks.locomotion.a2_visual.tracker_training import Session


@pytest.fixture
def data():
    torch.manual_seed(102)
    n = 18
    split = torch.arange(3).repeat_interleave(n//3)
    ds = SimpleNamespace(history=torch.randn(n, 10, 42), reference=torch.randn(n, 10, 49),
                         action=torch.randn(n, 12), event=torch.zeros(n, dtype=torch.long),
                         aux=torch.randn(n, 2, 26), aux_valid=torch.ones(n, 2, dtype=torch.bool), valid=torch.ones(n, dtype=torch.bool),
                         course=torch.zeros(n, dtype=torch.long), level=torch.zeros(n, dtype=torch.long),
                         clip=split.clone(), tick=torch.arange(n) % (n//3), split=split)
    ds.aux[..., 22:] = (ds.aux[..., 22:] > 0).float()
    ds.starts = torch.tensor([0, 6, 12])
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
    auxiliary = ResponseHead()
    optimizer = torch.optim.Adam([*policy.parameters(), *auxiliary.parameters()])
    loss = torch.nn.functional.huber_loss(policy(*train[:2]), train[2])
    terms = imitation_step(policy, auxiliary, optimizer, train[:-1], torch.zeros(len(train[0]), dtype=torch.bool))
    torch.testing.assert_close(terms[0], loss.detach())
    assert terms[1] > 0 and terms[4] > 0 and terms[5] > 0 and terms[6] == 10
    assert auxiliary.head.weight.grad.norm() > 0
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
                distinct_initial_conditions=distinct, stable=passed, up=0., down=0., forward_swaps=2.,
                backward_swaps=2., peak_rotation_error_deg=1., peak_rate_error=.1, unsupported_steps=0)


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
    ref[:, :, 45:] = 1.
    qpos = torch.full((n, 19), float(i))
    qpos[:, 1] += torch.arange(n)
    return dict(clip=clip, tick=torch.full_like(clip, i), qpos=qpos,
                qvel=torch.zeros(n, 18), motor=torch.zeros(n, 36), loaded=torch.ones(n, 4, dtype=torch.bool),
                history=torch.full((n, 10, 42), float(i)),
                reference=ref, active=torch.arange(n) < 2, warmstart=torch.zeros(n, 18),
                contact=torch.ones(n, 4, dtype=torch.bool), feet=torch.zeros(n, 4, 3),
                anchor=torch.zeros(n, 4, 3), tread=torch.zeros(n, 4), geometry=torch.zeros(n, 3))


class TestRelabeler:
    def recover(self, clip, tick, qpos, qvel, motor, loaded, *, feet, anchor, contact, warmstart, allow_replan):
        assert loaded.shape == (4,) and loaded.dtype == np.bool_ and loaded.all()
        assert warmstart.shape == (18,) and contact.shape == (4,) and feet.shape == anchor.shape == (4, 3)
        assert clip == 0 and np.all(qpos[7:] == tick) and qvel.shape == (18,) and motor.shape == (36,)
        return SimpleNamespace(action=np.full(12, tick) if tick % 2 else None, method="local",
                               aux=np.zeros((2, 26)), aux_valid=np.ones(2, dtype=bool),
                               attempted_replan=False, reason="rejected")


def test_relabel_states_are_pre_action_and_active(data):
    plan = CollectionPlan(data, TrackerCourse({(0, 0)}), 4, 8, 1)
    visits = Visits(data, plan, 8)
    for i in range(4):
        current = _snapshot(torch.tensor([0, 0, 1, 2]), i)
        visits(current)
        current["qpos"].fill_(-1.)
        current["history"].fill_(-1.)
    rows, stats = visits.validated(TestRelabeler(), [])
    assert stats[0]["tried"] == 8 and len(rows[0]["action"]) == 4
    assert torch.equal(rows[0]["action"][:, 0], rows[0]["history"][:, 0, 0])
    plan.training.clear()
    with pytest.raises(ValueError, match="held-out"):
        visits.validated(TestRelabeler(), [])


def _collection(clip_id, observer):
    observer(_snapshot(clip_id, 1))
    observer(_snapshot(clip_id, 2))
    return dict(final_tick=torch.full_like(clip_id, 2), failure=torch.zeros_like(clip_id),
                active_steps=2*len(clip_id), policy_steps=torch.full_like(clip_id, 2))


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
            return _report(course, level, distinct=4)

        def collect(self, policy, *, data, clip_id, start_tick, observer, seed):
            seen.append((int(clip_id[0]), seed))
            return _collection(clip_id, observer)

    sim = FakeSimulator()
    run = Session(data, {"identity": "fixture"}, args, 623001, tmp_path)
    run.closed_loop(sim, TestRelabeler())
    assert [split for split, _ in seen] == [1, 0, 1, 1 if smoke else 2]
    assert seen[0][1] == seen[2][1] and len({seed for _, seed in seen}) == 3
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
            return _report(course, level, distinct=4)

        def collect(self, policy, *, data, clip_id, start_tick, observer, seed):
            self.seen.append(0)
            if self.stop == 0:
                raise Interrupted
            return _collection(clip_id, observer)

    relabel = TestRelabeler()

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
    order, count = mixed_order(torch.zeros(nominal+verified, dtype=torch.long), nominal, 122)
    assert count == min(nominal//3, verified*4)
    assert torch.equal(order[order < nominal].sort().values, torch.arange(nominal))
    if count:
        repeated = torch.bincount(order[order >= nominal]-nominal, minlength=verified)
        assert repeated.max() <= 4 and repeated.max()-repeated.min() <= 1
    for chunk in order.split(128):
        assert int((chunk >= nominal).sum()) <= 32


def test_real_state_duplicates_replans_and_empty_event_are_bounded(data):
    data.event[3:6] = 4
    course = TrackerCourse({(0, 0)})
    plan = CollectionPlan(data, course, 32, 16, 1)
    visits = Visits(data, plan, 4)
    x = _snapshot(plan.clip, 1)
    x["active"].fill_(True)
    x["reference"][:8, 0, 24] = .03
    x["reference"][:, 0, 45:] = 1.
    visits(x)
    visits(x)

    class LocalAndReplan:
        def recover(self, *args, allow_replan, **kwargs):
            answer = TestRelabeler().recover(*args, allow_replan=allow_replan, **kwargs)
            answer.attempted_replan = allow_replan
            answer.method = "replan" if allow_replan else "local"
            return answer

    rows, stats = visits.validated(LocalAndReplan(), [])
    assert stats[0]["tried"] == 8 and stats[4]["tried"] == 0
    assert stats[0]["replanned"] == stats[0]["replan"] == 1
    assert stats[4]["unused_replans"] == 1
    assert len(rows[0]["qpos"].unique(dim=0)) == 8
    fresh, _ = visits.validated(LocalAndReplan(), rows)
    assert not set(fresh[0]["qpos"][:, 1].tolist()) & set(rows[0]["qpos"][:, 1].tolist())
    plan.feedback(data, dict(failure=torch.full_like(plan.clip, 6), final_tick=torch.ones_like(plan.clip),
                             policy_steps=torch.ones_like(plan.clip)), visits, stats)
    assert stats[4]["next_gap"] > 0 and stats[4]["next_lead"] > 0
    more = CollectionPlan(data, course, 32, 16, 2)
    assert more.lanes[4] > more.lanes[0] and sum(more.lanes.values()) == 32


def test_mixed_mid_epoch_resume_and_loss_accounting(tmp_path, data, args):
    args.batch_size, args.save_interval = 4, 1
    train = Session(data, {"id": 3}, args, 55, tmp_path)
    train.stage = 1
    train.corrections = [dict(course=0, level=0, history=data.history[:1], reference=data.reference[:1],
                              aux=data.aux[:1], aux_valid=data.aux_valid[:1], stratum=data.event[:1],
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

def test_auxiliary_uses_only_valid_pd_measurements_and_updates_shared_layers(data):
    policy, auxiliary = MotionTracker(), ResponseHead()
    batch = labels(data, 0, [(0, 0)])
    target = batch[3].clone()
    target[0, 1] = torch.nan
    target.requires_grad_()
    mask = batch[4]
    mask[0, 1] = False
    features = policy.features(batch[0], policy.encode(batch[1]))
    motion, contact, count = auxiliary(features, target, mask)
    (motion+contact).backward()
    assert count == 9 and torch.isfinite(motion+contact)
    assert target.grad is None
    assert policy.encoder.network[0].weight.grad.norm() > 0
    assert policy.decoder.network[0].weight.grad.norm() > 0
    assert policy.decoder.network[-1].weight.grad is None
    assert "head.weight" not in policy.state_dict()


def test_event_strata_balance_short_events_without_filling_missing_buckets():
    nominal = torch.tensor([0]*120+[23]*2+[24]*25)
    extra = torch.tensor([0]*60+[23]*10)
    order, n = mixed_order(torch.cat((nominal, extra)), len(nominal), 0)
    counts = torch.bincount(order)
    assert counts[:len(nominal)].min() >= 1 and counts.max() <= 4
    assert sum(counts[120:122]) == 8
    # 进入 120，加权后足首下 8、再次下探 60，两任务平分预算，后者缺失不补给进入。
    assert n == 188//6+188//12 and sum(counts[len(nominal):len(nominal)+60]) == 188//6

def test_split_return_hard_events_and_physical_arrival():
    # 训练路线包含单级和双级。自然起步的第二次后足下探只分配给双级路线。
    events = torch.tensor([[0]*10, [0, 0, 1, 1, 3, 3, 4, 4, 4, 4], [0, 0, 1, 1, 2, 2, 3, 4, 4, 4],
                           [0, 1, 3, 4, 4, 0, 1, 2, 3, 4]])
    clip = torch.arange(4).repeat_interleave(10)
    courses = torch.tensor([0, 2, 2, 3])
    qpos = torch.zeros(4, 10, 19)
    qpos[3, :, 0] = torch.tensor([0., .5, 1., 2., 3., 2., 1., .5, .2, 0.])
    d = SimpleNamespace(clip=clip, course=courses[clip], tick=torch.arange(40) % 10,
                        event=events.flatten(), valid=torch.ones_like(clip, dtype=torch.bool),
                        level=torch.zeros_like(clip), split=torch.zeros_like(clip), starts=torch.arange(4)*10,
                        bank=SimpleNamespace(qpos=qpos))
    codes = event_codes(d)
    assert (codes[-10:]-3*STRIDE).tolist() == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]
    course = TrackerCourse({(0, 0), (2, 0), (3, 0)})
    course.mastered = [0]*4
    plan = CollectionPlan(d, course, 4096, 2048, 13)
    chosen = plan.target == 2*STRIDE+2
    assert (plan.clip[chosen] == 2).all() and (plan.start[chosen] == 0).any()
    assert plan.start[plan.target == 3*STRIDE+6].max() == 5
    assert sum(plan.replans.values()) == 256 and sum(plan.quota.values()) == 2048
    visits = Visits(d, plan, 123)
    x = _snapshot(plan.clip, 4)
    x["active"] = chosen
    x["geometry"][:, 2] = 2
    x["tread"].fill_(1.)
    visits(x)
    assert visits.entered[chosen].all() and not visits.reached.any()
    x["tread"][:, 2] = 0.
    visits(x)
    assert visits.reached[chosen].all()


def test_instability_reverts_policy_head_and_optimizer(tmp_path, data, args):
    run = Session(data, {"id": 1}, args, 23, tmp_path)
    run.fit(run.course.groups())
    report = _report(0, 0)
    run._validation = lambda *args: dict(report)
    run.select(None)
    best = run.best
    run.epoch, run.stage = 0, 1
    run.fit(run.course.groups())
    report.update(stable=10)
    run.select(None)
    assert run.best["step"] < run.step and run.optimizer_steps == best["optimizer_steps"]
    assert run.course.mastered[0] == -1
    for key, layer in (("policy", run.policy), ("auxiliary", run.auxiliary)):
        for name, value in layer.state_dict().items():
            assert torch.equal(value, best[key][name])
    run.save()
    run.verify()

def test_retained_flat_margin_does_not_mask_stair_progress():
    start = [_report(0, 0), _report(2, 0, 0)]
    advanced = [_report(0, 0, 99), dict(_report(2, 0, 0), down=1.)]
    assert rank(advanced) > rank(start)


def test_final_evaluation_includes_earlier_training_groups(tmp_path, data, args):
    for key in ("history", "reference", "action", "event", "aux", "aux_valid", "valid", "split", "tick", "level"):
        values = getattr(data, key)
        setattr(data, key, torch.cat((values, values)))
    data.course = torch.arange(2).repeat_interleave(18)
    data.clip = torch.cat((data.clip, data.clip+3))
    run = Session(data, {"id": 2}, args, 14, tmp_path)
    run.fit([(0, 0), (1, 0)])
    run.best = dict(step=run.step)
    run.epoch, run.stage = 0, 1
    run.fit([(0, 0)])
    run.stage = args.rounds+1
    checked = []

    class Simulation:
        def evaluate(self, policy, course, level, *, clip_id, **kw):
            assert (data.split[clip_id*6] == 2).all()
            checked.append((course, level))
            return _report(course, level)

    run.closed_loop(Simulation(), None)
    assert checked == [(0, 0), (1, 0)]
