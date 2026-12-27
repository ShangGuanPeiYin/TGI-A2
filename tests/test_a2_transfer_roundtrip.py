# Copyright (c) 2026-2027 zh
"""历史部署动作等价、残差边界、价值迁移和拒绝空白初始化。"""

from dataclasses import replace
import os
from pathlib import Path

import pytest
import torch

from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import Critic
from src.tasks.locomotion.a2_stairs.learning import Runner, RoundTripImagination, settings
from src.tasks.locomotion.a2_stairs.transfer import (
    evaluation_actor, historical_actor, migrate_critic, transfer_world_model, validate_checkpoint,
)
from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor


@pytest.fixture(scope="module")
def source():
    path = Path(os.environ.get("A2_TGI_SOURCE",
        "logs/a2_tgi_260k_20261221/a2_supermimic/2026-12-23_11-19-58_239852_a2_tgi_reverse/model_227250.pt"))
    data = torch.load(path, weights_only=True, map_location="cpu")
    spec = replace(AlgorithmSpec(**data["spec"]), privileged_dim=252, semantic_id="a2_round_trip_eth_v3")
    return path, data, spec


@pytest.fixture(scope="module")
def v5():
    path = Path(os.environ.get("A2_V5_SOURCE",
        "logs/a2_v5_mixed_20261216/a2_supermimic/2026-12-16_16-45-13_562235_full_terrain_v5/model_110000.pt"))
    return path, torch.load(path, weights_only=True, map_location="cpu")


def test_v5_forward_and_reverse_control(v5, source):
    path, data = v5
    other_path, other, spec = source
    actor, meta = historical_actor(data, path, spec, settings(), dynamics=other, dynamics_path=other_path)
    expected, _ = checkpoint_actor(data)
    assert meta["actor_origin"] == "v5_actor" and meta["ema_origin"] == "v5_actor_clone"
    assert meta["dynamics"]["iteration"] == other["iteration"]
    assert meta["forward_pace_mix"] == 0. and meta["pace_mix"] == other["pace_mix"]
    assert not any(p.requires_grad for p in actor.eth_base.parameters())
    for k, v in actor.state_dict().items():
        assert torch.equal(data["actor"][k], v), k
    x = torch.zeros(10, 5, 259)
    x[:, :, 42] = torch.tensor([.16, .2, .25, .3, .5, 0., -.16, -.18, -.22, -.3])[:, None]
    x[:, :, 47:50] = torch.tensor([.1, .995, .15])
    x[:, :, -101:-1] = 1.
    x[[1, 9], :, -101:-1] = 0.
    x[[3, 4, 8], :, -201] = .20
    x[[4, 7], :, 3] = -.65
    x[[4, 7], :, 1] = x[[4, 7], :, 5] = -.8
    action = actor(x)
    torch.testing.assert_close(action[:6], expected(x)[:6], atol=0., rtol=0.)
    # 独立参考按旧 V6 部署控制律驱动 V5 的 ETH 和 MoE。
    expected.pitch_brake = expected.reverse_course = True
    expected.pace_mix = other["pace_mix"]
    expected.reverse_residual = other["reverse_residual"]
    expected.reverse_relief_extra = other.get("reverse_relief_extra", 0.)
    adapted = expected(x)
    assert not torch.equal(adapted[0], action[0])
    torch.testing.assert_close(action[6:], adapted[6:], atol=0., rtol=0.)


def test_v5_requires_separate_tgi(v5, source):
    path, data = v5
    other_path, other, spec = source
    with pytest.raises(ValueError):
        historical_actor(data, path, spec, settings())
    with pytest.raises(ValueError):
        historical_actor(data, path, spec, settings(), dynamics=data, dynamics_path=path)
    with pytest.raises(ValueError):
        historical_actor(other, other_path, spec, settings(), dynamics=other, dynamics_path=other_path)
    with pytest.raises(ValueError):
        Runner(None, 1, resume=path, dynamics_source=other_path)
    for key in ("eth_base.mlp.0.weight", "actor.network.0.weight", "normalizer.mean", "frame_normalizer.var"):
        weights = data["actor"].copy()
        del weights[key]
        with pytest.raises(RuntimeError, match="Missing key"):
            historical_actor(dict(data, actor=weights), path, spec, settings(), dynamics=other, dynamics_path=other_path)


def test_v5_ema_footholds_and_self_contained_resume(v5, source, tmp_path):
    from src.tasks.locomotion.a2_stairs.environment import Environment
    from src.tasks.locomotion.a2_stairs.terrain import TARGET

    path, data = v5
    other_path, other, _ = source
    env = Environment(2, "cpu", 18, flights=(TARGET,))
    try:
        r = Runner(env, 18, source=path, dynamics_source=other_path)
        assert r.predictor is r.model.foothold_predictor and r.predictor.ready
        for k, v in r.model.state_dict().items():
            src = data if k.startswith("foothold_predictor.") else other
            assert torch.equal(src["world_model"][k], v), k
        assert torch.equal(r.critic.net.network[2].weight, other["critic"]["net.network.2.weight"])
        assert set(r._ema) == {k for k, p in r.actor.named_parameters() if p.requires_grad}
        for k, v in r._ema.items():
            assert torch.equal(data["actor"][k], v) and r.actor.state_dict()[k].data_ptr() != v.data_ptr()
        r.reset_collection()
        history = r.history.clone()
        history[1, :, 42] = -.22
        action = r.agent(history)
        saved = tmp_path / "transfer.pt"
        r.source["path"] = str(tmp_path / "absent-policy.pt")
        r.source["dynamics"]["path"] = str(tmp_path / "absent-dynamics.pt")
        r.save(saved)
        state = torch.load(saved, weights_only=True)
        restored = Runner(env, 18, resume=saved)
        torch.testing.assert_close(evaluation_actor(state, "cpu")(history), action, atol=0., rtol=0.)
        torch.testing.assert_close(restored.agent(history), action, atol=0., rtol=0.)
        for key in ("actor_origin", "ema_origin", "dynamics", "forward_pace_mix"):
            damaged = state["source"].copy()
            del damaged[key]
            with pytest.raises(ValueError, match="provenance"):
                validate_checkpoint(dict(state, source=damaged))
        for d, key in ((data, "foothold_predictor.normalized.in_mean"), (other, "in_norm.mean")):
            incomplete = dict(d, world_model=d["world_model"].copy())
            del incomplete["world_model"][key]
            with pytest.raises(RuntimeError, match="Missing key"):
                transfer_world_model(r.model, incomplete if d is data else data, incomplete if d is other else other)
    finally:
        env.close()


def test_exact_deployment_and_residual_limits(source):
    path, data, spec = source
    original, _ = checkpoint_actor(data)
    actor, meta = historical_actor(data, path, spec, settings())
    assert meta["iteration"] == data["iteration"]
    assert not any(p.requires_grad for p in actor.eth_base.parameters())
    assert set(data["tgi"]["ema"]) == {k for k, p in actor.named_parameters() if p.requires_grad}
    x = torch.zeros(10, 5, 259)
    x[:, :, 42] = .25
    x[1::2, :, 42] = -.2
    # 平地、抬头、无有效点、高差 4 cm、高差 20 cm，各含正向与反向。
    x[:, :, -101:-1] = 1.
    x[2:4, :, 3] = -.55
    x[4:6, :, -101:-1] = 0.
    x[6:8, :, -201] = .04
    x[8:, :, -201] = .20
    torch.testing.assert_close(actor(x), original(x), atol=0., rtol=0.)
    start = original.residual_fraction(x)
    actor.set_progress(500)
    end = actor.residual_fraction(x)
    flat_fwd, flat_rev = .06, .06 * original.reverse_residual
    mid_blend = (.04 - actor.relief_start) / (actor.relief_end - actor.relief_start)
    expected = torch.tensor([
        flat_fwd, flat_rev,
        1., .65,
        1., .65,
        flat_fwd + (1. - flat_fwd) * mid_blend, flat_rev + (.65 - flat_rev) * mid_blend,
        1., .65,
    ])
    torch.testing.assert_close(end[:, 0], expected)
    actor.set_progress(250)
    torch.testing.assert_close(actor.residual_fraction(x), (start+end)/2)
    for n in (0, 250, 500):
        actor.set_progress(n)
        limit = actor.residual_limit * actor.residual_fraction(x)
        base = actor.corrected_base(x)
        action = actor(x)
        assert ((action - base).abs() <= limit + 1e-6).all()
        noise = torch.full_like(action, 100.)
        bounded = actor.bounded_action(x, action, noise)[0]
        torch.testing.assert_close(bounded, base + limit)
        imagined = RoundTripImagination.sample_action(actor, x, -noise)[0]
        torch.testing.assert_close(imagined, base - limit)


def test_critic_column_migration(source):
    _, data, spec = source
    critic = Critic(spec.privileged_dim, settings().critic_hidden)
    migrate_critic(critic, data["critic"])
    columns = [*range(119), *range(122, 137), *range(138, 231)]
    for name in ("net.network.0.weight", "normalizer.mean", "normalizer.var"):
        torch.testing.assert_close(critic.state_dict()[name][..., :227], data["critic"][name][..., columns])
    assert critic.normalizer.count == 2**16
    assert not critic.net.network[0].weight[:, 227:].any()
    assert not critic(torch.rand(4, spec.privileged_dim)).any()


def test_no_fresh_policy(source):
    path, data, spec = source
    with pytest.raises(ValueError):
        Runner(None, 1)
    with pytest.raises(ValueError):
        Runner(None, 1, source=path, resume=path)
    with pytest.raises(FileNotFoundError):
        Runner(None, 1, source=path.with_suffix(".missing"))
    with pytest.raises(ValueError):
        historical_actor({"spec": {"observation_dim": 254}}, path, spec, settings())
    for key in ("pace_mix", "reverse_residual"):
        partial = dict(data)
        del partial[key]
        with pytest.raises(ValueError):
            historical_actor(partial, path, spec, settings())
    with pytest.raises(ValueError, match="EMA"):
        historical_actor({**data, "tgi": {"ema": {}}}, path, spec, settings())
    with pytest.raises(ValueError):
        validate_checkpoint({"version": 2})


def test_rollback_restores_residual_progress_and_continues(source, tmp_path):
    from src.tasks.locomotion.a2_stairs.environment import Environment
    from src.tasks.locomotion.a2_stairs.terrain import TARGET
    from src.tasks.locomotion.a2_stairs.transfer import evaluation_actor

    path, _, _ = source
    seed = 982
    env = Environment(2, "cpu", seed, flights=(TARGET,))
    try:
        cfg = replace(settings(), wm_batch=4, wm_updates=1, imag_batch=4)
        r = Runner(env, seed, cfg, source=path)
        r.reset_collection()
        x = r.history.clone()
        x[:, :, 42] = -.20
        x[:, :, -101:-1] = 0.  # 倒退盲区能区分迁移开始（.28）与结束（.65）时的限幅。

        def guard(runner, updates, falls):
            runner.iteration = 200 + updates
            runner.learner.actor_updates = updates
            runner._set_progress(updates)
            runner._guard_totals.copy_(torch.tensor([falls, 1.+falls, 100.]))
            metrics = {}
            runner._collapse_guard(metrics)
            return metrics

        guard(r, 100, 0)
        initial = r.agent(x)
        guard(r, 400, 2)
        assert not torch.equal(r.agent(x), initial)
        saved = tmp_path / "guard.pt"
        r.save(saved)
        restored = Runner(env, seed, cfg, resume=saved)
        assert guard(restored, 450, 2)["guard/rollback"] == 1.
        assert restored.residual_updates == 100 and int(restored.learner.actor_updates) == 450
        torch.testing.assert_close(restored.agent(x), initial, atol=0., rtol=0.)
        restored.save(saved)
        checkpoint = torch.load(saved, weights_only=True)
        torch.testing.assert_close(evaluation_actor(checkpoint, "cpu")(x), initial, atol=0., rtol=0.)
        legacy = checkpoint["source"].copy()
        for key in ("actor_origin", "ema_origin", "forward_pace_mix"):
            del legacy[key]
        old_v3 = evaluation_actor(dict(checkpoint, source=legacy), "cpu")
        torch.testing.assert_close(old_v3(x), initial, atol=0., rtol=0.)
        resumed = Runner(env, seed, cfg, resume=saved)
        resumed.learn(1)
        assert resumed.residual_updates == 101 and int(resumed.learner.actor_updates) == 451
        checkpoint["residual_updates"] = 451
        with pytest.raises(ValueError, match="schedule"):
            validate_checkpoint(checkpoint)
    finally:
        env.close()
