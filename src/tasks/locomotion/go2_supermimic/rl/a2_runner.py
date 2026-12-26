# Copyright (c) 2026-2027 zh
"""内容：用 A2 真实转移校准价值，按物理暴露时间监控跌倒退化。"""

from copy import deepcopy

import torch

from ..mdp.a2_perception import supporting_feet
from ..mdp.reference_state import VELOCITY_HEADING
from .a2_flat_evaluation import absolute_joint_power
from .a2_scan_learner import A2ScanLearner
from .a2_tgi_transfer import StallInput, StepTwoSeeds, migrate_stall_input
from .runner import Go2SuperMimicRunner


def physical_returns(rewards, next_values, terminal, truncated, gamma):
    """达标和超时均在真实终态自举，只有跌倒等失败清零；三者都不跨越物理重置。"""
    value = next_values[-1]
    returns = []
    for index in reversed(range(len(rewards))):
        value = torch.where(truncated[index], next_values[index], value)
        value = rewards[index] + gamma * torch.where(terminal[index], 0.0, value)
        returns.append(value)
    return torch.stack(returns[::-1])


class GaitWindow:
    """按每足的总承重次数计算整个窗口的步频，避免逐拍取极值引入偏差。"""

    def __init__(self, flat_rows, down_rows, dt):
        self.flat_rows, self.down_rows, self.dt = flat_rows, down_rows, dt
        self.counts = torch.zeros(2, 4, device=flat_rows.device)
        self.drop = torch.zeros(3, device=flat_rows.device)
        self.steps = 0

    def clear(self):
        self.counts.zero_()
        self.drop.zero_()
        self.steps = 0

    def add(self, landed, vertical_velocity, down_active):
        self.counts[0] += landed[self.flat_rows].sum(0)
        self.counts[1] += (landed[self.down_rows] & down_active[:, None]).sum(0)
        speed = torch.where(down_active, -vertical_velocity[self.down_rows], 0.)
        self.drop[2] += down_active.sum()
        self.drop[0] = torch.maximum(self.drop[0], speed.max())
        self.drop[1] += (speed > 1.).sum()
        self.steps += 1

    def read(self):
        counts = self.counts.tolist()
        peak, over, frames = self.drop.tolist()
        metrics = {"gait/down_peak_drop_mps": peak,
                   "gait/down_drop_over_1_frame_rate": over / max(1., frames)}
        for name, events, rows in zip(("flat", "down"), counts, (self.flat_rows, self.down_rows)):
            seconds = self.dt * (self.steps * rows.numel() if name == "flat" else max(1., frames))
            metrics[f"gait/{name}_min_hz"] = min(events) / seconds
            metrics[f"gait/{name}_max_hz"] = max(events) / seconds
        return metrics


class A2ModelUpdates:
    """共享冲量监督、落点发布、策略平滑与物理退化回滚。"""

    def _model_batch(self, *, device_indices=False):
        if not self.task.cfg.terrain.tgi:
            return super()._model_batch(device_indices=device_indices)
        from agents.supermimic.buffer import Window
        from agents.supermimic.interfaces import TaskState

        # TGI 均匀抽样，真实终态当拍有效，之后不跨回合。FPM 保持原触地窗口。
        replay, horizon = self.replay, self.config.wm_window
        rows, starts = replay.sample_window_indices(self.config.wm_batch, horizon - 1)
        slots = (starts[:, None] + torch.arange(horizon, device=self.device)) % replay.capacity
        idx = slots, rows[:, None]
        done = replay.done[idx]
        valid = torch.cat((torch.ones_like(done[:, :1]), (~done[:, :-1]).cumprod(1).bool()), 1)
        targets = TaskState.from_flat(self._final_states[idx], replay.states.widths)
        return Window(replay.states.index((starts, rows)), replay.actions[idx], targets, valid, replay.terminated[idx])

    def improve_policy(self, *, freeze_actor):
        metrics = super().improve_policy(freeze_actor=freeze_actor)
        if self.task.cfg.terrain.tgi and not freeze_actor and not metrics["control_skipped"]:
            with torch.no_grad():
                params = dict(self.actor.named_parameters())
                torch._foreach_lerp_(list(self._ema.values()), [params[k] for k in self._ema], .005)
        return metrics

    def _make_world_model(self):
        if self.task.cfg.terrain.tgi:
            from .a2_tgi_model import A2ImpulseModel
            return A2ImpulseModel(self.task, self.config.wm_hidden)
        return super()._make_world_model()

    def _policy_metric_names(self):
        names = super()._policy_metric_names()
        if self.task.cfg.terrain.tgi:
            names.update(("tgi/event_share", "tgi/sym_loss", "tgi/lr_objective", "tgi/scan_coverage"))
        return names

    def fit_model_updates(self):
        from .a2_footholds import fit_foothold_predictor

        if self.task.cfg.terrain.tgi:
            self.model.last_errors.zero_()
        metrics, validity = super().fit_model_updates()
        if fit_foothold_predictor(self):
            self._restart_foothold_history()
        metrics.update(self.model.fpm_metrics())
        if self.task.cfg.terrain.tgi:
            names = ("tgi/state_mse", "tgi/force_mse", "tgi/load_bce",
                     "tgi/end_force_mse", "tgi/end_contact_bce", "tgi/leg_peak_mse")
            metrics.update(zip(names, self.model.last_errors / self.config.wm_updates, strict=True))
        return metrics, validity

    @torch.no_grad()
    def _restart_foothold_history(self):
        """重建当前决策历史，并将回放的策略采样边界移到下一条新转移。"""
        frame = self.task.observe(self.current, noisy=True)
        self.history = frame[:, None].repeat(1, self.spec.history_length, 1)
        self.replay.restart_policy_history()

    def _remember_safe_policy(self):
        # 检查点照常保存；候选策略须经实际行走指标检查才用作回滚目标。
        pass

    def _collapse_guard(self, metrics):
        if self.iteration % self.config.collapse_interval:
            return
        falls, square_error, steps = self._guard_totals.tolist()
        self._guard_totals.zero_()
        if not steps:
            return
        rate = 60.0 * falls / (steps * self.task.dt)
        error = square_error / steps
        metrics["guard/flat_falls_per_env_minute"] = rate
        metrics["guard/flat_tracking_mse"] = error
        if self.iteration <= self.learner.policy_start or not self.control_enabled:
            return
        if self._safe_fall_rate is None or (rate <= self._safe_fall_rate and error <= self._safe_tracking_error):
            super()._remember_safe_policy()
            if self.task.cfg.terrain.tgi:
                self._safe_ema = deepcopy(self._ema)
            self._safe_footholds = deepcopy(self.task.foothold_predictor.state_dict())
            self._safe_fall_rate, self._safe_tracking_error = rate, error
        degraded = (rate > self._safe_fall_rate * 1.5 + 1.0 and error > self._safe_tracking_error * 1.2)
        self._collapse_strikes = self._collapse_strikes + 1 if degraded else 0
        if self._collapse_strikes >= 2:
            for name in ("actor", "critic"):
                getattr(self, name).load_state_dict(self._safe_policy[name])
            if self.task.cfg.terrain.tgi:
                self._ema = deepcopy(self._safe_ema)
            self.task.foothold_predictor.load_state_dict(self._safe_footholds)
            self._restart_foothold_history()
            # TGI 的落点网络只由独立拟合器更新。
            if not self.task.cfg.terrain.tgi:
                for parameter in self.task.foothold_predictor.parameters():
                    self.learner.model_optimizer.state.pop(parameter, None)
            self.learner.reset_policy_optimizers()
            if not self.task.cfg.terrain.course_v2:
                self.learner.lr_multiplier *= 0.5
            self.learner.ramp_start = self.iteration
            self._collapse_strikes = 0
            metrics["guard/rollback"] = 1
            print(f"[WARN] A2 rollback at iteration {self.iteration}, falls/env/min={rate:.2f}", flush=True)


class A2SuperMimicRunner(A2ModelUpdates, Go2SuperMimicRunner):
    learner_class = A2ScanLearner

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.task.cfg.terrain.tgi:
            self._relief_start = 0
            self.replay.policy_positions = StepTwoSeeds(self.replay)
            self._final_states = torch.empty_like(self.replay.states.data)
            self._ema = {k: p.detach().clone() for k, p in self.actor.named_parameters() if p.requires_grad}
        self._fixed_collection_mask |= self.env.terrain_curriculum.flat_control
        self._flat_rows = self.env.terrain_curriculum.flat_control.nonzero().flatten()
        self._gait_window = None
        terrain = self.task.cfg.terrain
        if terrain.course_v6:
            down = (self.env.terrain_curriculum.groups == 3).nonzero().flatten()
            if down.numel():
                self._gait_window = GaitWindow(self._flat_rows, down, self.task.dt)
        self._guard_totals = torch.zeros(3, device=self.device)
        self._real_critic_skipped = torch.zeros((), dtype=torch.long, device=self.device)
        self._safe_fall_rate = None
        self._safe_tracking_error = None

    def _add_exploration(self, action, noise, observation):
        if self.task.cfg.experiment.eth_residual:
            # 以出动作的同一帧为基座，回放和上一动作都记录最终限幅值。
            base = self.actor.corrected_base(self.history if self.actor.pitch_brake else observation)
            limit = self.actor.residual_limit
            if self.actor.cadence_control:
                fraction = self.actor.residual_fraction(self.history)
                noise = noise * fraction
                limit = limit * fraction
            return (action + noise).clamp(min=base - limit, max=base + limit)
        return action + noise

    def _step_environment(self, action, observation):
        if self._gait_window is not None:
            # 自动重置会在同一拍改变地形。用本拍开始时的路线排除倒退平地复习。
            self._down_active = self.env.terrain_curriculum.family_ids[self._gait_window.down_rows] == 3
        if self.task.cfg.terrain.tgi:
            course = self.env.terrain_curriculum
            first = course.route_segment == 2
            result = self.env.step(action, decision_frame=self.history)
            self.replay.policy_positions.record(course, first, result.terminated | result.truncated,
                                                supporting_feet(self.current.physical).all(-1))
            return result
        return self.env.step(action, decision_frame=observation)

    def _make_learner(self):
        if self.execution.cuda_graph:
            raise ValueError("A2 scan-dependent rollout lengths require cuda_graph=False")
        if self.task.cfg.terrain.tgi:
            layers = self.critic.net.network
            if not isinstance(layers[0], StallInput):
                layers[0] = StallInput(layers[0])
        return super()._make_learner()

    def _migrate_checkpoint(self, data):
        if self.task.cfg.terrain.tgi:
            migrate_stall_input(data, self.spec.privileged_dim)
        if self.task.cfg.terrain.tgi and "tgi" in data:
            self.model.migrate_checkpoint(data)

    def _checkpoint_state(self):
        checkpoint = super()._checkpoint_state()
        if self.task.cfg.terrain.tgi:
            checkpoint["reverse_pitch_brake"] = self.actor.pitch_brake
            checkpoint["reverse_relief_start"] = self._relief_start
            checkpoint["reverse_relief_extra"] = self.actor.reverse_relief_extra
            checkpoint["tgi"] = {"ema": self._ema, "policy_start": self.learner.policy_start,
                                 "actor_frozen_until": self.learner.actor_frozen_until}
        if self.task.cfg.terrain.course_v3:
            checkpoint["a2_v3"] = True
        if self.task.cfg.terrain.course_v4:
            checkpoint["a2_v4"] = True
        if self.task.cfg.terrain.course_v5:
            checkpoint["a2_v5"] = True
            if self.task.cfg.terrain.v5_full:
                checkpoint["a2_v5_full"] = True
        if self.task.cfg.terrain.course_v6:
            checkpoint["a2_v6"] = True
            checkpoint["reverse_residual"] = self.actor.reverse_residual
            checkpoint["pace_mix"] = self.actor.pace_mix
        return checkpoint

    def _set_actor_progress(self):
        terrain = self.task.cfg.terrain
        # V4 迁移只重启优化排期，V3 动作限幅已经完成插值。
        elapsed = 1000 if terrain.course_v4 else self.iteration - self.config.schedule_start
        self.actor.set_v2_progress(elapsed, v3=terrain.course_v3)
        self.actor.set_cadence_control(terrain.course_v5, terrain.v5_full)
        self.actor.reverse_course = terrain.course_v6
        self.actor.pitch_brake = terrain.tgi
        if terrain.course_v6:
            elapsed = self.iteration - self.config.lr_restart_iteration
            if self.env.terrain_curriculum.schedule.paced:
                self.actor.reverse_residual = terrain.reverse_residual_max
                if terrain.tgi:
                    self.actor.set_reverse_relief(self.iteration - self._relief_start)
                self.actor.pace_mix = 1. if terrain.tgi else min(1., max(0., elapsed / 500.))
                return
            progress = min(1., max(0., elapsed / 3000.))
            initial = .14 if terrain.trot_course else .10
            self.actor.reverse_residual = initial + progress * (terrain.reverse_residual_max - initial)

    def collect(self, steps):
        # 第一轮前可能多次预填回放，统计应从首次正式采集开始。
        if self._gait_window is not None and self.session_iterations == 0:
            self._gait_window.clear()
        if self.task.cfg.terrain.course_v2:
            self._set_actor_progress()
        self._physical_samples = []
        self._sample_rows = torch.randperm(self.env.num_envs, device=self.device)[:128]
        metrics = super().collect(steps)
        if self.task.cfg.terrain.course_v2:
            # 晋级和回合累计量是快照，跨采集步求均值会导致出现小数次尝试。
            metrics.update({"task/" + k: v for k, v in self.env.last_metrics.items() if k.startswith("course/")})
        if self.control_enabled and self.iteration > 0:
            features, reward, bootstrap, terminal, truncated = map(torch.stack, zip(*self._physical_samples))
            targets = physical_returns(reward, bootstrap, terminal, truncated, self.config.gamma)
            inputs = features.flatten(0, 1)
            with torch.no_grad():
                metrics["value/real_return_bias"] = (self.critic(inputs) - targets.flatten()).mean()
            loss, skipped, count, _ = self.learner._fit_critic(inputs, targets.flatten())
            # 恢复后预填也拟合真实价值，其采集日志不会进入常规窗口。
            self._real_critic_skipped.add_(skipped)
            metrics["value/real_critic_skipped"] = skipped
            metrics["value/real_critic_skipped_total"] = self._real_critic_skipped.clone()
            self.learner.critic_updates.add_(count)
            metrics["value/real_return_loss"] = loss
        self._physical_samples.clear()
        return metrics

    @torch.no_grad()
    def _advance_collection(self, state, history, action, result):
        if self.task.cfg.terrain.tgi:
            self._final_states[self.replay.clock % self.replay.capacity].copy_(result.final_state.data)
        if self.iteration > 0:
            flat = self._flat_rows
            error = self.task.tracking_velocity(result.final_state.index(flat))[:, :2] - state.command[flat, :2]
            self._guard_totals[0] += result.terminated[flat].sum()
            self._guard_totals[1] += error.square().sum()
            self._guard_totals[2] += flat.numel()
        if self.control_enabled and self.iteration > 0:
            rows = self._sample_rows
            next_features = self.task.privileged(result.final_state.index(rows))
            self._physical_samples.append((
                self.task.privileged(state.index(rows)), result.reward[rows], self.critic(next_features),
                (result.terminated | self.env.last_stalled)[rows], result.truncated[rows],
            ))
        if self.task.cfg.terrain.course_v5:
            # 以物理终态计承重上升沿，避免重置后的初态混入上一回合。
            flat = self._flat_rows
            landed = self.task.support_latch(result.final_state) & ~self.task.support_latch(state)
            if self._gait_window is not None:
                self._gait_window.add(landed, result.final_state.physical[:, VELOCITY_HEADING.stop - 1], self._down_active)
            self._flat_hz = landed[flat].float().mean() / self.task.dt
            self._flat_power = absolute_joint_power(result.final_state.physical[flat]).mean()
        from ..mdp.a2_perception import patch_coverage
        updated = super()._advance_collection(state, history, action, result)
        self._patch_coverage = patch_coverage(updated[:, -1])
        return updated

    def _read_metric_window(self, window):
        metrics = super()._read_metric_window(window)
        if self._gait_window is not None:
            course = self.env.terrain_curriculum
            if self.task.cfg.terrain.tgi and course.explore is not None:
                for name, counts in zip(("up", "down"), course.session_starts[2:]):
                    metrics[f"tgi/{name}_layouts_seen"] = int(((counts > 0) & course.explore).sum())
                    metrics[f"tgi/{name}_20cm_40_starts"] = int(counts[course.long20])
            metrics.update(self._gait_window.read())
            metrics["gait/reverse_residual"] = self.actor.reverse_residual
            if self.task.cfg.terrain.tgi:
                metrics["gait/reverse_stair_limit"] = self.actor.reverse_residual + self.actor.reverse_relief_extra
            self._gait_window.clear()
        # 预热期间可能没有模型更新；计数为零的窗口不产生落点误差。
        if "perception/fpm_labels_window_sum" in metrics:
            labels = int(metrics.pop("perception/fpm_labels_window_sum"))
            distance = metrics.pop("perception/fpm_distance_m_window_sum")
            if labels:
                metrics["perception/fpm_xy_error_m"] = distance / labels
        else:
            labels = 0
        metrics["perception/fpm_touchdown_labels"] = labels
        return metrics

    def _collection_step_metrics(self):
        metrics = super()._collection_step_metrics()
        metrics["perception/patch_coverage"] = self._patch_coverage
        if self.task.cfg.terrain.course_v5:
            metrics["gait/flat_frequency_hz"] = self._flat_hz
            metrics["gait/flat_absolute_power_w"] = self._flat_power
        return metrics

    def load(self, path, *, continue_run=False, reset_critic=False):
        from .deployment import predictor_weights

        checkpoint = super().load(path, continue_run=continue_run, reset_critic=reset_critic)
        self._real_critic_skipped.zero_()
        self._guard_totals.zero_()
        self._safe_fall_rate = self._safe_tracking_error = None
        self.task.foothold_predictor.load_state_dict(predictor_weights(checkpoint))
        if self.task.cfg.terrain.tgi:
            self._relief_start = checkpoint.get("reverse_relief_start", self.iteration + 1)
            weights = checkpoint["tgi"]["ema"] if "tgi" in checkpoint else checkpoint["actor"]
            for key, value in self._ema.items():
                value.copy_(weights[key])
        if "a2_v6" in checkpoint and not self.task.cfg.terrain.course_v6:
            raise ValueError("V6 checkpoints require reverse descent")
        if self.task.cfg.terrain.course_v6 and "a2_v5_full" not in checkpoint:
            raise ValueError("V6 requires a full V5 source")
        if "a2_v5" in checkpoint and not self.task.cfg.terrain.course_v5:
            raise ValueError("V5 checkpoints require cadence control")
        if "a2_v5" in checkpoint and ("a2_v5_full" in checkpoint) != self.task.cfg.terrain.v5_full:
            raise ValueError("V5 resume must preserve the source terrain and scan handling")
        if "a2_v4" in checkpoint and not self.task.cfg.terrain.course_v4:
            raise ValueError("V4 checkpoints require their V4 terrain configuration")
        if self.task.cfg.terrain.course_v2:
            saved = checkpoint["config"]
            if self.task.cfg.terrain.course_v4:
                start = self.config.schedule_start
                if "tgi" in checkpoint:
                    if not self.task.cfg.terrain.tgi:
                        raise ValueError("TGI checkpoint requires TGI configuration")
                    self.model.load_state_dict(checkpoint["world_model"], strict=True)
                    self.learner.policy_start = checkpoint["tgi"]["policy_start"]
                    self.learner.actor_frozen_until = checkpoint["tgi"]["actor_frozen_until"]
                elif self.task.cfg.terrain.tgi:
                    if not (checkpoint.get("a2_v6") and checkpoint["pace_mix"] == 1.
                            and self.iteration == self.config.lr_restart_iteration):
                        raise ValueError("TGI migration requires a mature paced V6 at the restart iteration")
                else:
                    self.learner.actor_frozen_until = start + self.config.critic_warmup_iterations
                stage = "a2_v5" if self.task.cfg.terrain.course_v5 else "a2_v4"
                if self.task.cfg.terrain.course_v6:
                    stage = "a2_v6"
                if stage not in checkpoint:
                    minimum = 1 if "a2_v4" in checkpoint else 1000
                    if not (continue_run and reset_critic and self.iteration == start and
                            "a2_v3" in checkpoint and 0 < saved["schedule_start"] <= start - minimum):
                        raise ValueError(f"{stage} requires a matching source checkpoint and a fresh critic")
                    for optimizer in (self.learner.actor_optimizer, self.learner.model_optimizer):
                        optimizer.state.clear()
                    self.learner.schedule(self.iteration)
                    self._set_actor_progress()
                    print(f"[{stage}] Restored source policy and models, reset critic, Adam and course statistics; "
                          f"actor frozen through {self.learner.actor_frozen_until}", flush=True)
                    return checkpoint
                if not continue_run or reset_critic or start != saved["schedule_start"]:
                    raise ValueError(f"{stage} resume must preserve the critic and schedule origin")
                self.learner.schedule(self.iteration)
            if self.task.cfg.terrain.course_v3 and "a2_v3" not in checkpoint:
                if not (continue_run and not reset_critic and self.iteration == self.config.schedule_start
                        and 0 < saved["schedule_start"] <= self.iteration - 1000):
                    raise ValueError("V3 requires a matching V2 checkpoint and intact critic")
                # 新阶段不带入旧课程的统计和 Adam 动量，网络和全局步数已恢复。
                for optimizer in (self.learner.actor_optimizer, self.learner.critic_optimizer, self.learner.model_optimizer):
                    optimizer.state.clear()
                self.learner.schedule(self.iteration)
                self._set_actor_progress()
                print(f"[V3] Restored V2 networks at iteration {self.iteration}; reset Adam state and course metrics", flush=True)
                return checkpoint
            migrating = "schedule_start" not in saved or saved["schedule_start"] == 0
            if migrating:
                if not (continue_run and reset_critic and self.iteration == self.config.schedule_start):
                    raise ValueError("V2 migration requires continue_run, reset_critic and a matching schedule start")
                self.actor.enable_v2()
                self.learner.reset_policy_optimizers()
                print(f"[V2] Migrated actor and world model at iteration {self.iteration}; reset critic and policy optimizers", flush=True)
                return checkpoint
            if saved["schedule_start"] != self.config.schedule_start:
                raise ValueError("V2 resume requires the checkpoint schedule start")
            self._set_actor_progress()
            if "pace_mix" in checkpoint:
                # 保存的是最后实际采集所用的校准量，下一次 collect 再推进排期。
                self.actor.pace_mix = checkpoint["pace_mix"]
        if continue_run:
            self.env.load_curriculum_state_dict(checkpoint["go2_task"]["curriculum"])
            self.env.raw_env.common_step_counter = self.env.terrain_curriculum.control_steps
        return checkpoint
