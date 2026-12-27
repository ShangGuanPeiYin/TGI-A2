# Copyright (c) 2026-2027 zh
"""验证冻结 V5 的作用域、学生梯度和 SoftLeg 评估快照的独立性。"""

from copy import deepcopy
from dataclasses import asdict
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agents.supermimic.interfaces import AlgorithmSpec
from src.tasks.locomotion.a2_stairs import TASK_ID
from src.tasks.locomotion.a2_stairs.evaluation import _checkpoints
from src.tasks.locomotion.a2_stairs.learning import RoundTripImagination, Runner, settings
from src.tasks.locomotion.a2_stairs.transfer import (
    RoundTripActor, evaluation_actor, historical_actor, repair_ascent, validate_checkpoint,
)


SPEC = AlgorithmSpec(130, 80, 12, 259, 252, 127, 386, 3, "a2_round_trip_eth_v3", 5, "a2_roundtrip_eth_tgi_v3")


def histories():
    # 前四行是倒退、停稳、平地和全盲。其余各行是过渡速度、过渡高差、充分可见及历史可见。
    h = torch.zeros(8, 5, 259)
    h[:, :, 42] = torch.tensor([-.2, 0., .25, .25, .05, .25, .25, .25])[:, None]
    h[:, :, -101:-1] = 1.
    h[3, :, -101:-1] = 0.
    h[:, -1, -201] = .15
    h[2, :, -201] = 0.
    h[5, -1, -201] = .045
    h[7, -1, -201] = 0.
    h[7, 0, -201] = .17
    return h


def test_anchor_gating_statistics_and_gradients():
    config = settings()
    source = dict(reverse_residual=.28, reverse_relief_extra=.37, pace_mix=1.)
    teacher = RoundTripActor(SPEC, config, source)
    teacher.set_progress(500)
    h = histories()
    with torch.no_grad():
        teacher.actor.network[-1].bias.fill_(.25)
    student = deepcopy(teacher)
    policy = deepcopy(student)
    policy.enable_anchor(SPEC, config)
    # 首次迁移和展平历史的推理均与原策略完全一致。
    assert torch.equal(policy(h.flatten(1)), teacher(h))
    reference = policy.ascent_anchor
    frozen = deepcopy(reference.state_dict())
    for actor in (policy, student):
        actor.update_statistics(h)
        with torch.no_grad():
            actor.actor.network[-1].bias.add_(.3)
    assert all(torch.equal(v, frozen[k]) for k, v in reference.state_dict().items())
    assert all(not p.requires_grad for p in reference.parameters())
    action = policy(h)
    assert torch.equal(action[:4], student(h)[:4])
    gate = torch.tensor([0., 0., 0., 0., .5, .5, 1., 1.])[:, None]
    torch.testing.assert_close(action, torch.lerp(student(h), teacher(h), .9 * gate))
    imagined, logp = RoundTripImagination.sample_action(policy, h, torch.zeros_like(action))
    torch.testing.assert_close(imagined, action, atol=0., rtol=0.)
    assert not logp.any()
    imagined[6:].sum().backward()
    student(h)[6:].sum().backward()
    grad = policy.actor.network[-1].bias.grad
    assert grad.norm() > 0 and all(p.grad is None for p in reference.parameters())
    torch.testing.assert_close(grad, .1 * student.actor.network[-1].bias.grad)


def test_v3_repair_and_rejection_of_unprotected_resume(tmp_path):
    paths = [Path(os.environ.get(env, default)) for env, default in (
        ("A2_V5_SOURCE", "logs/a2_v5_mixed_20261216/a2_supermimic/2026-12-16_16-45-13_562235_full_terrain_v5/model_110000.pt"),
        ("A2_TGI_SOURCE", "logs/a2_tgi_260k_20261221/a2_supermimic/2026-12-23_11-19-58_239852_a2_tgi_reverse/model_227250.pt"))]
    v5, tgi = (torch.load(path, map_location="cpu", weights_only=True) for path in paths)
    actor, source = historical_actor(v5, paths[0], SPEC, settings(), dynamics=tgi, dynamics_path=paths[1])
    h = histories()
    actor.set_progress(500)
    reference = actor(h).detach()
    ema = {k: p.detach().clone() for k, p in actor.named_parameters() if p.requires_grad}
    ema[f"actor.network.{len(actor.actor.network)-1}.bias"].add_(.25)
    v3 = dict(version=3, task=TASK_ID, algorithm="supermimic_tgi", seed=112, steps=4000, iteration=750,
              residual_updates=500, learner=dict(actor_updates=500), guard={}, rollout=dict(training=True),
              actor=actor.state_dict(), source=source, spec=asdict(SPEC), config=asdict(settings()), ema=ema,
              predictor={"ready": torch.tensor(True)})
    old = tmp_path / "softleg.pt"
    torch.save(v3, old)
    deployed = evaluation_actor(v3, "cpu")
    assert deployed.ascent_anchor is None and not torch.equal(deployed(h), reference)
    legacy = evaluation_actor(dict(v3, rollout={}), "cpu")
    assert legacy.mix < deployed.mix and not torch.equal(legacy.residual_fraction(h), deployed.residual_fraction(h))
    with pytest.raises(ValueError, match="no frozen anchor"):
        Runner(SimpleNamespace(device=torch.device("cpu")), 112, resume=old)
    damaged = tmp_path / "wrong-source.pt"
    torch.save(dict(v3, source=dict(source, iteration=source["iteration"] + 1)), damaged)
    with pytest.raises(ValueError, match="original V5 source"):
        repair_ascent(damaged, paths[0])
    repaired = repair_ascent(old, paths[0])
    assert repaired["evaluation_only"] and not repaired.keys() & {"guard", "learner", "rollout"}
    assert set(repaired["ema"]) == set(ema)
    saved = tmp_path / "eval.pt"
    torch.save(repaired, saved)
    v4 = torch.load(saved, weights_only=True)
    restored = evaluation_actor(v4, "cpu")
    assert torch.equal(restored(h)[:4], deployed(h)[:4])
    torch.testing.assert_close(restored(h)[6:], torch.lerp(deployed(h)[6:], reference[6:], .90))
    with pytest.raises(ValueError, match="Evaluation-only"):
        Runner(SimpleNamespace(device=torch.device("cpu")), 112, resume=saved)
    with pytest.raises(ValueError, match="provenance"):
        validate_checkpoint(dict(v4, source=source))
    with pytest.raises(ValueError, match="EMA"):
        evaluation_actor(dict(v4, ema=dict(ema, extra=torch.zeros(1))), "cpu")
    trained = tmp_path / "trained.pt"
    train_state = dict(v3, seed=113, version=4, source=v4["source"], actor=v4["actor"])
    torch.save(train_state, trained)
    with pytest.raises(ValueError, match="Mixed checkpoint origins"):
        list(_checkpoints([saved, trained]))
    other = tmp_path / "other.pt"
    torch.save(dict(train_state, seed=114), other)
    assert len(list(_checkpoints([trained, other]))) == 2
    torch.save(dict(train_state, seed=114, source=dict(v4["source"], iteration=1)), other)
    with pytest.raises(ValueError, match="Mixed checkpoint origins"):
        list(_checkpoints([trained, other]))
    rollback = v4["actor"].copy()
    key = "ascent_anchor.normalizer.mean"
    rollback[key] = rollback[key] + 1.
    guard = dict(policy=dict(actor=rollback), ema=ema, residual_updates=400)
    with pytest.raises(ValueError, match="rollback anchor"):
        validate_checkpoint(dict(v3, version=4, source=v4["source"], actor=v4["actor"], guard=guard))
    del v4["actor"]["ascent_anchor.frame_normalizer.mean"]
    with pytest.raises(RuntimeError, match="Missing key"):
        evaluation_actor(v4, "cpu")
