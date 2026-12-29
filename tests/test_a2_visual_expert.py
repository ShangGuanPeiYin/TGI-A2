# Copyright (c) 2026-2027 zh
"""校验 MPC 控制帧、几何契约、坐标变换、承重与换向同步。"""

import numpy as np
import pytest
import torch

from src.tasks.locomotion.a2_visual.expert import ExpertBank


def sample(course=3, length=50):
    q = np.zeros((length, 19))
    q[:, 0] = q[:, 7] = np.arange(length) * .02
    q[:, 3] = 1.
    return dict(course=course, level=0, geometry=[.1, .3, 2] if course else [0., 0., 0.],
                time=np.arange(length) * .02, dt=.02, qpos=q, qvel=np.zeros((length, 18)),
                feet=np.zeros((length, 4, 3)), command=np.tile([.25, 0., 0.], (length, 1)),
                contact=np.ones((length, 4), dtype=bool))


def test_expert_pairing_and_relative_frame(tmp_path):
    np.savez(tmp_path / "A.npz", **sample(0, 2))
    np.savez(tmp_path / "B.npz", **sample())
    bank = ExpertBank.load(tmp_path, "cpu")
    ids = bank.select(torch.tensor([0, 3]), torch.tensor([1, 0]))
    assert ids.tolist() == [0, 1] and not bank.available[3, 1]
    quat = torch.tensor([[1., 0., 0., 0.], [2**-.5, 0., 0., 2**-.5]])
    ref = bank.reference(ids, torch.zeros(2, dtype=torch.long), torch.zeros(2, 3), quat)
    assert ref.shape == (2, 10, 33)
    # 平地两帧，未来超界复用本片段末帧。第二个机身绕 z 正转 90 度。
    torch.testing.assert_close(ref[0, -1, :1], torch.tensor([.02]))
    torch.testing.assert_close(ref[1, :, 0], torch.arange(10) * .1)
    torch.testing.assert_close(ref[1, -1, 24:], torch.tensor([0., -.9, 0., 0., -1., 0., 1., 0., 0.]))


@pytest.mark.parametrize("bad", [dict(geometry=[.20, .3, 2]), dict(dt=.002), dict(time=np.ones(50)),
                                  dict(contact=np.ones((50, 4))), dict(qpos=np.zeros((50, 19)))])
def test_expert_validation(tmp_path, bad):
    np.savez(tmp_path / "A.npz", **(sample() | bad))
    with pytest.raises(ValueError):
        ExpertBank.load(tmp_path, "cpu")


def test_expert_ambiguity(tmp_path):
    for name in ("A.npz", "B.npz"):
        np.savez(tmp_path / name, **sample())
    with pytest.raises(ValueError, match="Ambiguous"):
        ExpertBank.load(tmp_path, "cpu")


def test_monotonic_match():
    clip = sample()
    clip["contact"][4:, 0] = False
    clip["command"][8, 0] = 0.
    clip["command"][9:, 0] = -.22
    clip["qpos"][9:, 0] = .16 - .02 * np.arange(1, 42)
    bank = ExpertBank([clip], "cpu")
    frame = torch.tensor([0, 2, 3, 3, 8, 8, 49, 11])
    ids = torch.zeros_like(frame)
    xyz = bank.qpos[ids, frame, :3]
    xyz[:, 0] += torch.tensor([.10, .10, 0., -.20, 0., 0., 0., .20])
    command = bank.command[ids, frame]
    command[5, 0] = -.22
    next_frame = bank.match(ids, frame, xyz, bank.feet[ids, frame], bank.contact[ids, frame], command)
    # 不跨越换足；换足边缘空间进度已到时不会因为接触晚一拍而卡住。
    assert next_frame.tolist() == [2, 3, 4, 3, 8, 9, 49, 11]


def test_response_signs_exclude_noise_and_resets():
    from tools.a2_visual_response import agreement, valid_mask

    ends = torch.tensor([[False, False], [True, False], [False, False], [True, True]])
    assert valid_mask({"terminal": ends}).tolist() == [[True, True], [True, True], [False, True], [False, True]]
    real = torch.tensor([1., -.5, 0., 1e-8])
    result = agreement(real, real, real.abs(), 1e-5)
    assert result["eligible"] == 2 and result["excluded"] == 2
    assert result["physics_vs_model_fd"] == 1. and result["physics_vs_gradient"] == .5
    with pytest.raises(FloatingPointError):
        agreement(real, real, real * float("nan"), 1e-5)


def test_first_exit_movement_has_bounded_grace_only_after_stairs():
    from src.tasks.locomotion.a2_stairs.route import Failure, M, Phase, advance, initial

    # 5 条离梯后状态分别为刚离梯、超出宽限、已走过首个 8 cm、平地练习、仍在梯上。
    count = 5
    layout = torch.tensor([[2., .1, .3]]).repeat(count, 1)
    layout[3, 0] = 0.
    m = initial(layout, torch.tensor([[.25, .22]]).repeat(count, 1), .02)
    m[:, M.PHASE] = Phase.EXIT
    m[-1, M.PHASE] = Phase.UP
    m[:, M.IDLE] = torch.tensor([149., 199., 149., 149., 149.])
    m[:, M.ORIGIN] = -1.
    m[2, M.ANCHOR] = m[2, M.BEST] = .08
    p = torch.zeros(count, 130)
    p[:, 0], p[:, 3], p[:, 70], p[:, -1] = .4, -1., -1., .4
    p[0, 70] -= .06415
    p[2, 70] -= .08
    origin, clearance = torch.zeros(count, 3), torch.ones(count)
    result = advance(m, p, origin, .02, clearance, stop_at_exit=True)
    assert result[:, M.FAIL].tolist() == [0, Failure.STALL, Failure.STALL, Failure.STALL, Failure.STALL]
    prior = advance(m, p, origin, .02, clearance)
    assert prior[0, M.FAIL] == Failure.STALL
    p[0, 70] = -1.08165
    result = advance(result, p, origin, .02, clearance, stop_at_exit=True)
    assert result[0, M.IDLE] == result[0, M.FAIL] == 0 and result[0, M.ANCHOR] > .08
