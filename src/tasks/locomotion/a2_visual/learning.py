# Copyright (c) 2026-2027 zh
"""双分支确定性想象、单向潜空间对齐及 TGI 价值自举。"""

from dataclasses import dataclass, replace

import torch

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.interfaces import append_history
from agents.supermimic.learner import Learner, _step_if_finite, clip_gradients, frozen
from ..a2_stairs.route import Failure, M, Phase
from ..go2_supermimic.mdp.reference_state import CONTACT_FOUND
from ..go2_supermimic.rl.a2_tgi_imagination import TGIData, grounded_returns, touchdown_event


@dataclass
class VisualConfig(SuperMimicConfig):
    alignment_coef: float = .01


def settings(horizon=32, *, smoke=False, probe=False):
    if horizon not in (8, 16, 32):
        raise ValueError("Expected 8, 16 or 32 imagination steps")
    cfg = VisualConfig(
        replay_capacity=24, collect_steps=8, warmup_iterations=100, wm_rewarmup_iterations=0,
        critic_warmup_iterations=100, wm_batch=1024, wm_updates=8, imag_batch=512, horizon=horizon,
        learning_rate=1.5e-4, wm_optimizer="muon_adam", actor_optimizer="muon_adam",
        actor_ramp_iterations=200, lr_decay_iterations=60000, lr_final_frac=.375,
        critic_epochs=3, critic_minibatches=4, compile_imagination=False, action_noise=.1,
        wm_prioritized_frac=0., wm_archive_frac=0., archive_size=0, driver_frac=0., velocity_loss_coef=0.)
    if probe:
        # 单轮全规格资源探测，复用正式批次和网络，不可作为续训起点。
        return replace(cfg, warmup_iterations=0, critic_warmup_iterations=0)
    if smoke:
        return replace(cfg, replay_capacity=16, warmup_iterations=0, critic_warmup_iterations=0,
                       wm_hidden=(32, 32, 32), actor_hidden=(32, 32), critic_hidden=(32, 16),
                       wm_batch=4, wm_updates=1, imag_batch=8, critic_epochs=1,
                       critic_minibatches=1, actor_ramp_iterations=1)
    return cfg


class VisualImagination:
    """从实际采集的动作前状态出发。模型和价值参数冻结，保留输入梯度。"""

    def __init__(self, task, actor, model, critic, config):
        self.task, self.actor, self.model, self.critic, self.config = task, actor, model, critic, config

    def outcome(self, state, action, predicted, clearance):
        task = self.task
        route = task.route(predicted)
        success = route[:, M.PHASE] == Phase.SUCCESS
        boundary = route[:, M.PHASE] != task.route(state)[:, M.PHASE]
        p = predicted.physical
        survival = (torch.sigmoid(clearance / .005) * torch.sigmoid((p[:, 0] - .16) / .01)
                    * torch.sigmoid((-.529919 - p[:, 3]) / .025))
        failure = torch.where(task.terminal(predicted), 1., 1. - survival)
        cost = torch.where(success, 0., failure)
        reward = sum(task.reward_terms(state, action, predicted, failure_probability=cost).values())
        return reward, failure, boundary

    def rollout(self, seed, horizon):
        task, cfg = self.task, self.config
        state, history = seed.state, seed.history
        visual = task.branch(state).bool()
        features = [task.privileged(state)]
        rewards, failures, events, errors, coverage = [], [], [], [], []
        reasons = []
        for t in range(horizon):
            reference, terrain = task.reference(state), task.map_tensor(state)
            action = self.actor(history, terrain, reference, visual)
            errors.append(self.actor.alignment(history[visual], terrain[visual], reference[visual]))
            coverage.append(terrain[visual, 1].mean())
            predicted, unsupported, clearance = self.model.transition(state, action)
            reward, failure, boundary = self.outcome(state, action, predicted, clearance)
            events.append(boundary | touchdown_event(state.physical[:, CONTACT_FOUND],
                                                      predicted.physical[:, CONTACT_FOUND], unsupported))
            rewards.append(reward)
            failures.append(failure)
            reasons.append(task.route(predicted)[:, M.FAIL].detach())
            features.append(task.privileged(predicted))
            if t + 1 < horizon:
                state = task.imagine_lidar(predicted)
                history = append_history(history, task.observe(state, noisy=True))

        r, d, event = (torch.stack(items, 1) for items in (rewards, failures, events))
        features = torch.stack(features, 1)
        values = self.critic(features)
        discounted, bootstrap, targets = grounded_returns(r, d, values, event, cfg.gamma, cfg.lam)
        survival = torch.cat((torch.ones_like(d[:, :1]), (1 - d.detach()).cumprod(1)), 1)
        valid = survival[:, :-1] > 0
        # 对齐只训练感知编码器，按有效的感知状态均值计入，避免随步长线性放大。
        alignment = torch.stack(errors, 1)[valid[visual]].mean()
        objective = discounted + bootstrap - cfg.alignment_coef * alignment
        metrics = {"alignment_mse": alignment.detach(), "tgi/event_share": event[valid].float().mean(),
                   "tgi/scan_coverage": torch.stack(coverage).mean(), "visual_share": visual.float().mean()}
        causes = torch.stack(reasons, 1)
        for failure in Failure:
            if failure != Failure.NONE:
                metrics[f"imagined_failure/{failure.name}"] = ((causes == failure) & valid).float().sum(1).mean()
        return TGIData(objective, r.detach(), d.detach(), features.detach(), survival[:, -1],
                       discounted.detach(), bootstrap.detach(), survival, targets, metrics)


def gradient_norm(module):
    return torch.stack([p.grad.norm() for p in module.parameters() if p.grad is not None]).norm()


class VisualLearner(Learner):
    imagination_type = VisualImagination

    def improve(self, seed, *, freeze_actor=False):
        cfg = self.config
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.model_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        metrics, features, labels = {}, [], []
        with frozen(self.model, self.critic), torch.set_grad_enabled(not freeze_actor):
            for part, horizon in self._imagination_batches(seed):
                data = self.imagination.rollout(part, horizon)
                weight = len(part.history) / len(seed.history)
                loss = -data.objective.mean()
                if not freeze_actor:
                    (loss * weight).backward()
                inputs, targets = data.critic_samples(data.targets)
                features.append(inputs)
                labels.append(targets)
                values = dict(data.extra_metrics(), actor_loss=loss.detach(),
                              discounted_reward=data.discounted_reward.mean(), bootstrap=data.bootstrap.mean(),
                              survival_h=data.survival.mean(), imagined_reward=data.rewards.mean())
                for name, value in values.items():
                    metrics[name] = metrics.get(name, 0) + weight * value
                del loss, data
        if not freeze_actor:
            policy = self.actor.perception
            metrics["motion_grad"] = gradient_norm(self.actor.motion)
            metrics["visual_grad"] = gradient_norm(policy.encoder)
            metrics["map_grad"] = gradient_norm(policy.terrain)
            metrics["decoder_grad"] = gradient_norm(policy.decoder)
            gradient = clip_gradients(self.actor.parameters(), cfg.grad_clip, cfg.grad_clip_element)
            finite = torch.isfinite(gradient) & torch.isfinite(metrics["actor_loss"])
            self.nonfinite_steps.add_(~finite)
            _step_if_finite(self.actor_optimizer, finite)
            self.actor_updates.add_(finite)
            metrics.update(control_grad_norm=gradient, control_skipped=(~finite).float(),
                           control_learning_rate=self.actor_optimizer.param_groups[0]["lr"])
        value, skipped, updates, _ = self._fit_critic(torch.cat(features), torch.cat(labels))
        self.critic_updates.add_(updates)
        self.nonfinite_steps.add_(skipped)
        metrics.update(critic_loss=value, critic_skipped=skipped)
        return metrics
