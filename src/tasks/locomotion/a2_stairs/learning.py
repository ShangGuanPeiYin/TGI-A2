# Copyright (c) 2026-2027 zh
"""A2 往返使用 SuperMimic 历史策略和 TGI 接触动力学。"""

from copy import deepcopy
from dataclasses import asdict

import torch

from agents.supermimic.config import ExecutionConfig, SuperMimicConfig
from agents.supermimic.imagine import Imagination
from agents.supermimic.interfaces import EnvStep
from agents.supermimic.learner import Learner
from agents.supermimic.runner import SuperMimicRunner
from ..go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN
from ..go2_supermimic.rl.a2_runner import A2ModelUpdates, physical_returns
from ..go2_supermimic.rl.a2_tgi_imagination import IMAG_NOISE, TGIImagination
from . import TASK_ID
from .route import Failure, M, Phase, rewards
from .terrain import Curriculum
from .transfer import (
    ASCENT_ANCHOR, RoundTripActor, historical_actor, migrate_critic, transfer_world_model, validate_checkpoint,
)


def settings():
    return SuperMimicConfig(
        replay_capacity=96, collect_steps=8, warmup_iterations=100, wm_rewarmup_iterations=100,
        critic_warmup_iterations=100, wm_batch=1024, wm_updates=8, imag_batch=512,
        learning_rate=1.5e-4, actor_lr_scale=.30, wm_optimizer="muon_adam", actor_ramp_iterations=200,
        lr_decay_iterations=60000, lr_final_frac=.375, critic_epochs=3, critic_minibatches=4,
        compile_imagination=False, action_noise=.3, collect_det_frac=.25, wm_prioritized_frac=0.,
        wm_archive_frac=0., archive_size=0, driver_frac=0.)


class StairSeeds:
    """将一半想象起点定向采样至活跃楼梯或临边状态，其余保留全局均匀采样。"""

    def __init__(self, replay):
        self.replay = replay
        self.tags = torch.zeros_like(replay.done)

    def record(self, state, task):
        route = task.route(state)
        phase, count, edge = route[:, M.PHASE], route[:, M.COUNT], route[:, M.EDGE]
        x = state.physical[:, 70] - state.context[:, CONTEXT_ORIGIN.start]
        active = (count > 0) & (
            (phase == Phase.UP) | (phase == Phase.DOWN)
            | ((phase == Phase.APPROACH) & (x >= -edge - .8))
            | ((phase == Phase.RETURN) & (x <= edge + .8))
        )
        self.tags[self.replay.clock % self.replay.capacity].copy_(active)

    def __call__(self, rows, absolute):
        r = self.replay
        quota = len(rows) // 2
        if not quota or r.policy_size == 0:
            return rows, absolute
        times = torch.arange(r.clock - r.policy_size, r.clock, device=rows.device)
        tags = self.tags[times % r.capacity]
        candidates = tags.any(0).nonzero().flatten()
        if not len(candidates):
            return rows, absolute
        order = (torch.randperm(len(candidates), device=rows.device)[:quota]
                 if len(candidates) >= quota
                 else torch.randint(len(candidates), (quota,), device=rows.device))
        chosen = candidates[order]
        score = torch.rand(len(times), len(chosen), device=rows.device)
        index = score.masked_fill(~tags[:, chosen], -1.).argmax(0)
        rows = rows.clone()
        absolute = absolute.clone()
        rows[-len(chosen):] = chosen
        absolute[-len(chosen):] = times[index]
        return rows, absolute


class RoundTripImagination(TGIImagination):
    def __init__(self, task, actor, model, critic, config):
        Imagination.__init__(self, task, actor, model, critic, config)
        self.lidar = None

    @staticmethod
    def sample_action(actor, history, noise):
        action, raw, fraction = actor.bounded_action(history, actor(history), noise * IMAG_NOISE)
        # 分数函数只更新当拍分布，路径梯度另由可微动作传递。
        delta = (raw.detach() - actor(history.detach())) / (IMAG_NOISE * fraction)
        logp = -.5 * delta.square().sum(-1)
        return action, logp

    def outcome(self, state, action, predicted, base_clearance, history):
        route = self.task.route(predicted)
        terminal = (route[:, M.FAIL] > 0) | (route[:, M.PHASE] == Phase.SUCCESS)
        boundary = route[:, M.PHASE] != self.task.route(state)[:, M.PHASE]
        p = predicted.physical
        survival = (torch.sigmoid(base_clearance / .005) * torch.sigmoid((p[:, 0] - .16) / .01)
                    * torch.sigmoid((-.529919 - p[:, 3]) / .025))
        failure = torch.where(terminal, 1., 1. - survival)
        cost_probability = torch.where(route[:, M.PHASE] == Phase.SUCCESS, 0., failure)
        reward = sum(rewards(self.task, state, action, predicted, failure_probability=cost_probability).values())
        return reward, failure, torch.zeros_like(terminal), boundary


class RoundTripLearner(Learner):
    imagination_type = RoundTripImagination


class Runner(A2ModelUpdates, SuperMimicRunner):
    learner_class = RoundTripLearner

    def __init__(self, env, seed, config=None, *, source=None, dynamics_source=None, resume=None):
        if (source is None) == (resume is None) or (resume is not None and dynamics_source is not None):
            raise ValueError("Specify a policy source with optional dynamics, or a round-trip resume checkpoint")
        cfg = config or settings()
        if source is not None:
            data = torch.load(source, map_location="cpu", weights_only=True)
            dynamics = (torch.load(dynamics_source, map_location="cpu", weights_only=True)
                        if dynamics_source is not None else None)
            actor, self.source = historical_actor(data, source, env.task.spec, cfg,
                                                  dynamics=dynamics, dynamics_path=dynamics_source)
            if dynamics is not None:
                actor.enable_anchor(env.task.spec, cfg)
                self.source["ascent_anchor"] = ASCENT_ANCHOR.copy()
        else:
            data = torch.load(resume, map_location=env.device, weights_only=True)
            validate_checkpoint(data)
            if data.get("evaluation_only"):
                raise ValueError("Evaluation-only V4 checkpoints cannot resume training")
            if data["version"] == 3 and "dynamics" in data["source"]:
                raise ValueError("Dual-source V3 has no frozen anchor. Use --source V5 --dynamics-source V6 for V4")
            if "training" not in data["rollout"]:
                raise ValueError("Pre-SoftLeg V3 checkpoints support evaluation only")
            if (data["rollout"]["device_rng"] is not None) != (env.device.type == "cuda"):
                raise ValueError("Physical resume requires the same CPU/CUDA backend")
            self.source = data["source"]
            actor = RoundTripActor(env.task.spec, cfg, self.source)
        execution = ExecutionConfig(imag_microbatch=256, critic_microbatch=512, wm_compile=False,
                                    cuda_graph=False, fused_adam=env.device.type == "cuda",
                                    metric_interval=10, replay_history_storage="full" if env.practice else "frames")
        super().__init__(env, cfg, execution=execution, actor=actor)
        self.learner.actor_frozen_until = cfg.warmup_iterations + cfg.critic_warmup_iterations
        self.seed = seed
        self.predictor = self.task.foothold_predictor
        self._ema = {k: p.detach().clone() for k, p in self.actor.named_parameters() if p.requires_grad}
        self._final_states = torch.empty_like(self.replay.states.data)
        self.replay.policy_positions = StairSeeds(self.replay)
        self._guard_totals = torch.zeros(3, device=self.device)
        self._safe_fall_rate = self._safe_tracking_error = None
        self.residual_updates = 0
        if source is not None:
            # 冲量模型和价值先验来自 TGI，旧优化器不传递动量与学习率进度。
            transfer_world_model(self.model, data, dynamics)
            migrate_critic(self.critic, (data if dynamics is None else dynamics)["critic"])
        else:
            self._restore(data)

    def _add_exploration(self, action, noise, observation):
        return self.actor.bounded_action(self.history, action, noise)[0]

    def improve_policy(self, *, freeze_actor):
        metrics = super().improve_policy(freeze_actor=freeze_actor)
        if not freeze_actor and not metrics["control_skipped"]:
            self._set_progress(self.residual_updates + 1)
        metrics["transfer/residual_mix"] = self.actor.mix
        return metrics

    def _set_progress(self, updates):
        self.residual_updates = updates
        self.actor.set_progress(updates)

    def _collapse_guard(self, metrics):
        previous = self._safe_policy
        super()._collapse_guard(metrics)
        if self._safe_policy is not previous:
            self._safe_progress = self.residual_updates
        if metrics.get("guard/rollback"):
            # 策略、EMA、落点头已经由 A2 护栏同步回滚，匹配该时刻的动作边界。
            self._set_progress(self._safe_progress)

    @property
    def agent(self):
        policy = deepcopy(self.actor)
        policy.load_state_dict({**self.actor.state_dict(), **self._ema})
        return policy.eval()

    def reset_collection(self):
        self.history = self.env.reset()
        self.current = self.env.state
        self.replay.clear()
        self.replay.policy_positions.tags.zero_()
        self.episode_returns.zero_()
        self.episode_lengths.zero_()
        self.completed_episodes.clear()

    def _restart_foothold_history(self):
        super()._restart_foothold_history()
        self.env.history = self.history
        self.env.samples.clear()

    def _step_environment(self, action, observation):
        final, self.terms, done = self.env.step(action)
        return EnvStep(final, self.env.state, sum(self.terms.values()), done, torch.zeros_like(done), self.env.rows)

    def _next_history(self, history, result, done):
        return self.env.history

    def _collection_step_metrics(self):
        return {"reward/" + name: term.mean() for name, term in self.terms.items()}

    @torch.no_grad()
    def _advance_collection(self, state, history, action, result):
        self._final_states[self.replay.clock % self.replay.capacity].copy_(result.final_state.data)
        self.replay.policy_positions.record(state, self.task)
        route = self.task.route(result.final_state)
        ok = route[:, M.PHASE] == Phase.SUCCESS
        done = result.terminated | result.truncated
        self.successes.add_(ok.sum())
        # 各课程都有两米接近段，取前一米，避免将首级碰撞计作平地退化。
        prior = self.task.route(state)
        is_stair = prior[:, M.COUNT] > 0
        self.stair_done.add_((done & is_stair).sum())
        self.stair_ok.add_((ok & is_stair).sum())
        self.flat_done.add_((done & ~is_stair).sum())
        self.flat_ok.add_((ok & ~is_stair).sum())
        self.leg_hits.add_((is_stair & (result.final_state.physical[:, 121] >= 5.)).sum())
        self.stair_steps.add_(is_stair.sum())
        flat = (prior[:, M.PHASE] <= Phase.UP) & (prior[:, M.BEST] < 1.) & (prior[:, M.UP] == 0)
        error = result.final_state.physical[:, 4:6] - state.command[:, :2]
        self._guard_totals[0] += (flat & (route[:, M.FAIL] == Failure.FALL)).sum()
        self._guard_totals[1] += (flat * error.square().sum(-1)).sum()
        self._guard_totals[2] += flat.sum()
        if self.iteration > self.learner.policy_start:
            rows = self.sample_rows
            self.samples.append((self.task.privileged(state.index(rows)), result.reward[rows],
                                 self.critic(self.task.privileged(result.final_state.index(rows))),
                                 result.terminated[rows], result.truncated[rows]))
        return super()._advance_collection(state, history, action, result)

    def collect(self, steps):
        self.samples = []
        self.successes = torch.zeros((), device=self.device)
        self.stair_done = torch.zeros((), device=self.device)
        self.stair_ok = torch.zeros((), device=self.device)
        self.flat_done = torch.zeros((), device=self.device)
        self.flat_ok = torch.zeros((), device=self.device)
        self.leg_hits = torch.zeros((), device=self.device)
        self.stair_steps = torch.zeros((), device=self.device)
        self.sample_rows = torch.randperm(self.env.n, device=self.device)[:128]
        metrics = super().collect(steps)
        # 成功也要终止自举，通用采集器将全部终止都计入失败，此处校正日志。
        metrics["failures"] -= self.successes
        metrics["episode/success_window_sum"] = self.successes
        metrics["course/stair_episodes_window_sum"] = self.stair_done
        metrics["course/stair_success_window_sum"] = self.stair_ok
        metrics["course/flat_episodes_window_sum"] = self.flat_done
        metrics["course/flat_success_window_sum"] = self.flat_ok
        metrics["course/stair_leg_contact_rate"] = self.leg_hits / self.stair_steps.clamp_min(1.)
        if self.samples:
            features, *trajectory = map(torch.stack, zip(*self.samples))
            targets = physical_returns(*trajectory, self.config.gamma)
            loss, skipped, count, _ = self.learner._fit_critic(features.flatten(0, 1), targets.flatten())
            self.learner.critic_updates.add_(count)
            self.learner.nonfinite_steps.add_(skipped)
            metrics["value/real_return_loss"] = loss
            metrics["value/real_critic_skipped"] = skipped
        return metrics

    def _checkpoint_state(self):
        guard = dict(totals=self._guard_totals, strikes=self._collapse_strikes)
        if self._safe_policy is not None:
            guard.update(policy=self._safe_policy, ema=self._safe_ema, predictor=self._safe_footholds,
                         residual_updates=self._safe_progress, fall_rate=self._safe_fall_rate,
                         tracking_error=self._safe_tracking_error)
        version = 4 if self.actor.ascent_anchor is not None else 3
        return dict(super()._checkpoint_state(), task=TASK_ID, version=version, algorithm="supermimic_tgi",
                    source=self.source, residual_updates=self.residual_updates, guard=guard,
                    seed=self.seed, steps=self.real_steps, rollout=self.env.snapshot(),
                    curriculum=asdict(self.env.curriculum), ema=self._ema, predictor=self.predictor.state_dict(),
                    lr_multiplier=self.learner.lr_multiplier, ramp_start=self.learner.ramp_start)

    def _restore(self, data):
        if (data["seed"], data["spec"], data["config"]) != (self.seed, asdict(self.spec), asdict(self.config)):
            raise ValueError("Incompatible round-trip checkpoint")
        if set(data["ema"]) != set(self._ema):
            raise ValueError("Incomplete EMA parameters")
        self.actor.load_state_dict(data["actor"])
        self._set_progress(data["residual_updates"])
        guard = data["guard"]
        self._guard_totals.copy_(guard["totals"])
        self._collapse_strikes = guard["strikes"]
        if "policy" in guard:
            self._safe_policy, self._safe_ema = guard["policy"], guard["ema"]
            self._safe_footholds, self._safe_progress = guard["predictor"], guard["residual_updates"]
            self._safe_fall_rate, self._safe_tracking_error = guard["fall_rate"], guard["tracking_error"]
        self.model.load_state_dict(data["world_model"])
        # 落点头也注册在世界模型中，显式使用与独立评估相同的发布快照。
        self.predictor.load_state_dict(data["predictor"])
        self.critic.load_state_dict(data["critic"])
        self.learner.load_state_dict(data["learner"])
        self.learner.nonfinite_steps = data["learner"]["nonfinite_steps"]
        self.learner.lr_multiplier, self.learner.ramp_start = data["lr_multiplier"], data["ramp_start"]
        self._ema = data["ema"]
        self.env.curriculum = Curriculum(**data["curriculum"])
        self.iteration, self.real_steps, self.imagined_steps = data["iteration"], data["steps"], data["imagined_steps"]
        self.env.resume(data["rollout"])
        self.current, self.history = self.env.state, self.env.history
