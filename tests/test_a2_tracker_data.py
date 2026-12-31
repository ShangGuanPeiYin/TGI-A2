# Copyright (c) 2026-2027 zh
"""运动跟踪器的发令前对时、独立轨迹、实体接触和电机时序。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.locomotion.a2_visual import tracker_pd as pd
from src.tasks.locomotion.a2_visual.tracker_data import DEFAULT, FORMAT, TrackerData, proprio


def sample(course=0, source="a", split=0, level=0, offset=0., count=2):
    n = 57
    q = torch.zeros(n, 19)
    q[:, 0] = torch.arange(n)*.004
    q[:, 3] = 1.
    q[:, 7:] = torch.tensor(DEFAULT)
    v = torch.zeros(n, 18)
    v[1:, 0] = .2
    x = q.clone()
    x[1:, 0] += .001
    feet = torch.zeros(n, 4, 3)
    feet[..., 0] = q[:, None, 0]+.2
    action = torch.arange(n).float()[:, None].repeat(1, 12)*.01
    contact = torch.ones(n, 4, dtype=torch.bool)
    contact[5:, 1] = False
    geometry = (0., 0., 0)
    if course:
        h, d = (.1, .3) if level == 0 else (.15, .26)
        geometry = (h, d, count)
        start = -1.-offset if course != 2 else (count-1)*d+.44+offset
        q[:, 0] += start
        x[:, 0] += start
    return dict(course=course, level=level, source=source, split=split, plan=(offset,), geometry=geometry,
                qpos=q, qvel=v, feet=feet, contact=contact, command=torch.zeros(n, 3),
                pd_qpos=x, pd_qvel=v.clone(), motor=torch.zeros(n, 36), action=action,
                valid=torch.ones(n, dtype=torch.bool), exact_replay=True)


def test_causal_history_and_reference_end_padding(tmp_path):
    routes = [sample(), sample(source="b", split=1, offset=.01)]
    path = tmp_path/"data.pt"
    torch.save(dict(format=FORMAT, routes=routes), path)
    d = TrackerData.load(path, "cpu")
    assert d.history.shape == (114, 10, 42) and d.reference.shape == (114, 10, 49)
    assert d.tick[57] == 0 and d.clip[57] == 1
    assert torch.equal(d.history[57], d.history[0])
    assert not d.history[57, :, -12:].any()
    assert torch.equal(d.history[11, :, -12:], d.action[1:11])
    torch.testing.assert_close(d.reference[0, :, 24], torch.arange(10)*.02)
    torch.testing.assert_close(d.reference[1, 0, 24], torch.tensor(-.001))
    torch.testing.assert_close(d.reference[0, :, 33], .2+torch.arange(10)*.02)
    assert d.reference[0, :, 46].tolist() == [1.]+[0.]*9
    assert torch.equal(d.reference[56, -1], d.reference[56, 0])
    # 执行时再次从同一帧计算，参考不能用真实下一拍的位置或原始 MPC 位姿对齐。
    i = torch.tensor([0, 11, 56, 57, 98])
    actual = d.bank.reference(d.clip[i], d.tick[i], d.pd_qpos[i, :3], d.pd_qpos[i, 3:7])
    torch.testing.assert_close(actual, d.reference[i])


def test_body_axes_and_rotation():
    route = sample()
    d = TrackerData([route], "cpu")
    q = route["qpos"][:1].clone()
    q[:, 3:7] = torch.tensor([2**-.5, 0., 0., 2**-.5])
    v = torch.arange(18).float()[None]
    obs = proprio(q, v, torch.ones(1, 12))
    torch.testing.assert_close(obs[0, :6], torch.tensor([0., 0., -1., 3., 4., 5.]))
    assert not obs[0, 6:18].any()
    assert torch.equal(obs[0, 18:30], v[0, 6:])
    tick = torch.zeros(1, dtype=torch.long)
    ref = d.bank.reference(tick, tick, q[:, :3], q[:, 3:7])
    torch.testing.assert_close(ref[0, 0, 33:36], torch.tensor([0., -.2, 0.]))


def test_route_split_by_geometry_and_start_position():
    with pytest.raises(ValueError, match="leaked"):
        TrackerData([sample(1), sample(2, "b", 1)], "cpu")
    d = TrackerData([sample(1), sample(2, "b", 1, offset=.03), sample(3, "c", 2, offset=-.03)], "cpu")
    assert d.bank.course.tolist() == [1, 2, 3]
    # 可用级数充足的档位必须按级数分离，改变闭环起点不能规避。
    with pytest.raises(ValueError, match="leaked"):
        TrackerData([sample(1, level=2, count=3), sample(2, "b", 1, 2, .03, 3)], "cpu")
    with pytest.raises(ValueError, match="Duplicate"):
        TrackerData([sample(), sample(source="b")], "cpu")
    with pytest.raises(ValueError, match="validated"):
        TrackerData([sample() | dict(exact_replay=False)], "cpu")


def test_inverse_pd_and_clock():
    time = np.arange(30)*.002
    qpos, qvel = np.ones((30, 19)), np.full((30, 18), 2.)
    sent = np.tile(np.arange(30)[:, None], (1, 12))
    raw = dict(qpos=qpos, qvel=qvel, time=time, sent=sent)
    expected = 1.+2.*pd.KD/pd.KP+np.array([4.5, 14.5])[:, None]/pd.KP
    np.testing.assert_allclose(pd.targets(raw), expected)
    time[10] += .001
    with pytest.raises(ValueError, match="clock"):
        pd.targets(raw)


def test_transport_delay_and_response(monkeypatch):
    servo = pd.Servo.__new__(pd.Servo)
    servo.model, servo.limit = None, 1.2*pd.KP
    state = SimpleNamespace(qpos=np.zeros(19), qvel=np.zeros(18), ctrl=np.zeros(12))
    recorded = []
    monkeypatch.setattr(pd.mujoco, "mj_step", lambda m, d: recorded.append(d.ctrl.copy()))
    queue = servo.apply(state, np.zeros((3, 12)), np.ones(12)*2)
    assert not np.any(recorded[:2])
    np.testing.assert_allclose(recorded[2], pd.ALPHA*servo.limit)
    np.testing.assert_allclose(queue[2], (1.-(1.-pd.ALPHA)**8)*servo.limit)
    np.testing.assert_allclose(queue[0], servo.limit)


def test_relabel_forbids_heldout_and_rejects_far_state(monkeypatch):
    d = TrackerData([sample(), sample(source="b", split=1, offset=.01)], "cpu")
    relabel = pd.Relabeler(d, None)
    raw = {k: np.zeros((21, 19)) for k in ("qpos", "qvel", "feet")}
    monkeypatch.setattr(relabel, "_load", lambda c: (None, raw, np.zeros((2, 12))))
    args = (np.ones(19), np.zeros(18), np.zeros(36), np.zeros(4, bool))
    assert relabel(0, 0, *args) is None
    assert relabel(0, 2, *args) is None
    with pytest.raises(ValueError, match="held-out"):
        relabel(1, 0, *args)


@pytest.mark.parametrize("supported", [True, False])
def test_one_missed_leg_cannot_hide_in_mean_support(supported):
    planned = np.full((40, 4), 20.*supported)
    measured = np.full((10, 4), supported)
    measured[:, 2] = not supported
    assert np.mean((planned[10:20] >= 6.) == measured) == .75
    assert not pd.supports(planned, 10, measured)
    assert not pd.supports(planned, 10, measured[:1])
    planned[15:, 2] = 20.*(not supported)
    # 换相边界前后 5 个物理子步可接受，超出窗口不能提前换相。
    assert pd.supports(planned, 10, measured)
    assert not pd.supports(planned, 9, measured)
    assert pd.supports(planned, 14, measured[:1])
    planned[:10, 2] = planned[20:, 2] = 20.*(not supported)
    planned[10:20, 2] = 20.*supported
    assert not pd.supports(planned, 10, measured)
