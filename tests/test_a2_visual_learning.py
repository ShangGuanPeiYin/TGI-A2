# Copyright (c) 2026-2027 zh
"""双分支动作来源、对齐反传、边缘截断、采样与训练入口的 CPU 回归。"""

from types import SimpleNamespace

import pytest
import torch

from src.tasks.locomotion.a2_visual.learning import grounded_returns, settings
from src.tasks.locomotion.a2_visual.policy import MAP, REFERENCE, VisualActor
from src.tasks.locomotion.a2_visual.runner import balanced_lanes
from src.tasks.locomotion.a2_visual.training import train_parser, training_signature


@pytest.fixture
def actor():
    torch.manual_seed(13)
    spec = SimpleNamespace(observation_dim=45, history_length=5, action_dim=12)
    return VisualActor(spec, settings(8, smoke=True))


def test_alignment_has_only_sensor_gradients(actor):
    history = torch.randn(4, 5, 45, requires_grad=True)
    terrain = torch.randn(4, *MAP, requires_grad=True)
    reference = torch.randn(4, *REFERENCE, requires_grad=True)
    actor.alignment(history, terrain, reference).mean().backward()
    for module in (actor.perception.terrain, actor.perception.encoder):
        assert all(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())
    for module in (actor.motion, actor.perception.decoder):
        assert all(p.grad is None for p in module.parameters())
    assert history.grad is None and reference.grad is None and terrain.grad is None


def test_shared_decoder_and_independent_perception(actor):
    history = torch.randn(4, 5, 45)
    terrain, reference = torch.randn(4, *MAP), torch.randn(4, *REFERENCE)
    visual = torch.tensor([False, True, False, True])
    action = actor(history, terrain, reference, visual)
    policy = actor.inference()
    assert action.shape == (4, 12) and not hasattr(policy, "motion")
    torch.testing.assert_close(action[visual], policy(history[visual], terrain[visual]))
    torch.testing.assert_close(action[visual], actor(history, terrain, -reference, visual)[visual])
    torch.testing.assert_close(action[~visual], actor(history, -terrain, reference, visual)[~visual])
    for mode in (True, False):
        actor.zero_grad(set_to_none=True)
        actor(history, terrain, reference, visual)[visual == mode].square().mean().backward()
        for module, expected in ((actor.perception.decoder, True), (actor.motion, not mode),
                                 (actor.perception.encoder, mode), (actor.perception.terrain, mode)):
            assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters()) == expected


def test_zero_command_pose_is_trainable_full_action(actor):
    # 只把末层偏置置为自然起点均值，静止指令也能学会完整目标，无残差或固定增量。
    default = torch.tensor([-.1, .9, -1.8] * 4)
    poses = torch.tensor([[0., .70, -1.41] * 4, [0., .76, -1.52] * 4])
    actor.initialize_pose(poses, default, .25)
    layer = actor.perception.decoder.network[-1]
    history = torch.zeros(2, 5, 45)
    terrain = torch.zeros(2, *MAP)
    with torch.no_grad():
        layer.weight.zero_()
    action = actor.perception(history, terrain)
    torch.testing.assert_close(action * .25 + default, poses.mean(0).expand(2, 12))
    assert action.max() > 1.
    action.mean().backward()
    assert (layer.bias.grad > 0).all()
    with torch.no_grad():
        layer.bias.zero_()
    torch.testing.assert_close(actor.perception(history, terrain), torch.zeros_like(action))


def test_balanced_microbatches_and_terminal_bootstrap():
    rows, steps = balanced_lanes(torch.randint(4096, (512,)), torch.arange(512), 4096)
    assert ((rows.view(-1, 64) >= 2048).sum(1) == 32).all() and steps[-1] == 511
    r = torch.ones((2, 3), requires_grad=True)
    d = torch.tensor([[0., 0., 0.], [0., 1., 0.]])
    values = torch.arange(4.).repeat(2, 1).requires_grad_()
    event = torch.tensor([[False, True, False], [False, True, False]])
    reward, bootstrap, labels = grounded_returns(r, d, values, event, .9, .95)
    torch.testing.assert_close(bootstrap, torch.tensor([.9**2 * 2, 0.]))
    (reward + bootstrap).sum().backward()
    assert (r.grad[:, 2] == 0).all() and values.grad[0, 2] > 0 and values.grad[1, 2] == 0
    assert not labels.requires_grad and labels[0, 1] > labels[1, 1]


def test_warmup_and_strict_expert_requirements(tmp_path):
    args = train_parser().parse_args(["--expert", str(tmp_path), "--device", "cpu", "--num-envs", "8",
                                      "--output", str(tmp_path), "--max-iterations", "1000"])
    cfg = settings(args.horizon)
    assert cfg.horizon == 32 and cfg.warmup_iterations == cfg.critic_warmup_iterations == 100
    probe = settings(args.horizon, probe=True)
    assert probe.warmup_iterations == 0 and probe.critic_warmup_iterations == 0
    assert (cfg.wm_hidden, cfg.imag_batch) == (probe.wm_hidden, probe.imag_batch)
    bank = SimpleNamespace(available=torch.ones(4, 12, dtype=torch.bool), lengths=torch.tensor([20]),
                           geometry=torch.zeros(1, 3))
    bank.available[3, 11] = False
    with pytest.raises(ValueError, match="Missing levels"):
        training_signature(args, bank)
    args.smoke = True
    assert training_signature(args, bank)["smoke"]
