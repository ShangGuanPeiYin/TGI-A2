# Copyright (c) 2026-2027 zh
"""验证真实 PD 开环窗口与在线数据的隔离、混合比例及独立模型校准。"""

from types import SimpleNamespace

import pytest
import torch

from agents.supermimic.buffer import Replay, Window
from agents.supermimic.interfaces import TaskState
from agents.supermimic.tgi import IncrementNorm
from src.tasks.locomotion.a2_visual.runner import Runner, model_batch
from src.tasks.locomotion.a2_visual.supervision import PDWindows, separate_holdout, validate_masks


def test_holdout_includes_warmup_and_terminal_measurement():
    clip, intervals = torch.tensor([0, 0]), {0: [(183, 200)]}
    separate_holdout(clip, torch.tensor([174, 208]), intervals)
    for ticks in ((175, 208), (174, 207)):
        with pytest.raises(ValueError, match="held-out"):
            separate_holdout(clip, torch.tensor(ticks), intervals)


def test_pd_mask_keeps_last_step_but_excludes_reset():
    valid = torch.tensor([[True, True, False]])
    done = torch.tensor([[False, True, False]])
    validate_masks(valid, done)
    for corrupted in (torch.ones_like(valid), torch.tensor([[True, False, False]])):
        with pytest.raises(ValueError, match="resets"):
            validate_masks(corrupted, done)


def test_windows_mix_only_at_model_boundary():
    spec = SimpleNamespace(state_dim=1, memory_dim=2, command_dim=1, context_dim=1,
                           history_length=5, observation_dim=45, action_dim=12)
    replay = Replay(spec, 8, 24, "cpu")
    replay.clock = replay.size = 24
    runner = SimpleNamespace(task=SimpleNamespace(cfg=SimpleNamespace(terrain=SimpleNamespace(tgi=True))),
                             replay=replay, config=SimpleNamespace(wm_window=8, wm_batch=64),
                             _final_states=torch.zeros_like(replay.states.data))
    source = PDWindows.__new__(PDWindows)
    source.data, source.size = {"clip": torch.tensor([1])}, 16
    state = TaskState.from_flat(torch.ones(1, 5), replay.states.widths)
    target = TaskState.from_flat(torch.ones(1, 8, 5), replay.states.widths)
    source.window = Window(state, torch.ones(1, 8, 12), target, torch.ones(1, 8, dtype=torch.bool),
                           torch.zeros(1, 8, dtype=torch.bool))
    window = model_batch(runner, source)
    assert window.actions.shape == (64, 8, 12)
    assert window.initial.data[:48].eq(0).all() and window.targets.data[48:].eq(1).all()
    assert window.valid.all() and window.actions[:, 0, 0].sum() == 16
    assert replay.sample_seeds(64).state.data.eq(0).all() and not replay.actions.any()


def test_normalization_keeps_three_parts_online():
    source = PDWindows.__new__(PDWindows)
    norm = IncrementNorm(1)
    norm.update(torch.zeros(3000, 1))
    source.statistics = (norm.prepare_update(torch.full((2, 1), 4.)),)
    model = SimpleNamespace(apply_statistics=lambda stats: norm.apply_update(stats[0]))
    source.add_statistics(model, norm.count.clone())
    assert norm.count == 4000 and norm.mean == 1. and norm.var == 3.
    norm.update(torch.zeros(300, 1))
    source.add_statistics(model, torch.tensor(300.))
    assert norm.count == 4400
    torch.testing.assert_close(norm.mean, torch.tensor([1.]))
    torch.testing.assert_close(norm.var, torch.tensor([3.]))


def test_calibration_only_replaces_model_and_optimizer(tmp_path):
    old = dict(model=torch.tensor([1.]), actor=torch.tensor([2.]), critic=torch.tensor([3.]),
               learner=dict(model=1, actor=4, critic=5, model_updates=6), iteration=201,
               clock=1608, replay=torch.tensor([7.]), rollout=torch.get_rng_state())
    path = tmp_path / "previous.pt"
    torch.save(old, path)
    learner = SimpleNamespace(state_dict=lambda: dict(model=10, actor=20, critic=30, model_updates=206))
    runner = SimpleNamespace(model=SimpleNamespace(state_dict=lambda: torch.tensor([8.])), learner=learner)
    Runner.save_calibration(runner, path, tmp_path, {"pd_windows": {}})
    new = torch.load(tmp_path / "latest.pt", weights_only=True)
    for k in ("actor", "critic", "rollout", "replay"):
        assert torch.equal(new[k], old[k])
    assert new["clock"] == 1608 and new["iteration"] == 201 and new["model"].item() == 8.
    assert new["learner"] == dict(model=10, actor=4, critic=5, model_updates=206)
