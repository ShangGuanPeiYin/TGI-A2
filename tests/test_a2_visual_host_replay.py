# Copyright (c) 2026-2027 zh
"""不启动物理或学习，逐位比对主存回放和原生回放的采样与续接。"""

from types import SimpleNamespace

import pytest
import torch

from agents.supermimic.buffer import Replay
from agents.supermimic.interfaces import EnvStep, TaskState
from src.tasks.locomotion.a2_visual.runner import HostReplay, Runner, balanced_lanes, model_batch


def buffers(cls, device):
    spec = SimpleNamespace(state_dim=130, memory_dim=1041, command_dim=3, context_dim=126,
                           action_dim=12, history_length=5, observation_dim=45)
    replay = cls(spec, 8, 24, device)
    replay.policy_positions = lambda r, t: balanced_lanes(r, t, 8)
    return SimpleNamespace(replay=replay, _final_states=torch.zeros_like(replay.states.data),
                           config=SimpleNamespace(wm_window=8, wm_batch=256), device=device,
                           task=SimpleNamespace(cfg=SimpleNamespace(terrain=SimpleNamespace(tgi=True))))


def draw(runner):
    window = model_batch(runner)
    seed = runner.replay.sample_seeds(64)
    return (window.initial.data, window.targets.data, window.actions, window.valid, window.terminated,
            seed.state.data, seed.history, torch.get_rng_state(),
            torch.cuda.get_rng_state(runner.device) if runner.device.type == "cuda" else torch.empty(0))


@pytest.mark.parametrize("steps", (8, 51))
@pytest.mark.parametrize("backend", ("cpu", pytest.param(
    "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))))
def test_host_replay_matches_original(steps, backend, tmp_path):
    device = torch.device(backend)
    standard, host = buffers(Replay, device), buffers(HostReplay, device)
    torch.manual_seed(112)
    for t in range(steps):
        state = TaskState.from_flat(torch.randn(8, 1300, device=device), standard.replay.states.widths)
        state.physical[:, 0] = torch.arange(8, device=device)
        final = state.detached_clone()
        final.physical[:, 0] += 100
        history = torch.randn(8, 5, 45, device=device)
        action = torch.randn(8, 12, device=device)
        done = (torch.arange(8, device=device) + t) % 5 == 0
        zeros = torch.zeros(8, device=device)
        result = EnvStep(final, state, zeros, done, torch.zeros_like(done), zeros)
        for runner in (standard, host):
            runner._final_states[t % 24].copy_(final.data)
            runner.replay.add(state, history, action, result)
    path = tmp_path / "transfer.pt"
    torch.save(Runner.replay_state(host), path)
    restored = buffers(Replay, device)
    saved = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    for key, x in Runner.replay_state(restored).items():
        assert torch.equal(saved[key], Runner.replay_state(standard)[key].cpu())
        x.copy_(saved[key])
    restored.replay.clock, restored.replay.size = steps, min(24, steps)
    rng = torch.get_rng_state()
    if device.type == "cuda":
        cuda_rng = torch.cuda.get_rng_state(device)
    expected = draw(standard)
    for source in (host, restored):
        torch.set_rng_state(rng)
        if device.type == "cuda":
            torch.cuda.set_rng_state(cuda_rng, device)
        for a, b in zip(expected, draw(source), strict=True):
            assert a.device == b.device and a.dtype == b.dtype and torch.equal(a, b)
    assert expected[3][:, 0].all() and not expected[3][:, -1].any()
    assert (expected[1][:, :, 0] >= 100).all()
    assert torch.equal(expected[5][:, 0] >= 4, torch.arange(64, device=device) % 2 == 1)
    with pytest.raises(ValueError):
        host.replay.sample_seeds(2, device_indices=True)
