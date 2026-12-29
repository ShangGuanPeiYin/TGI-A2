# Copyright (c) 2026-2027 zh
"""A2 双分支物理采集、TGI 监督、策略优化与可续训快照。"""

from dataclasses import asdict
import time
from types import SimpleNamespace

import torch

from agents.supermimic.buffer import Replay, Seed, Window
from agents.supermimic.config import ExecutionConfig
from agents.supermimic.interfaces import EnvStep
from agents.supermimic.policy import Critic
from ..a2_stairs.route import Failure, M
from ..go2_supermimic.rl.a2_runner import A2ModelUpdates
from ..go2_supermimic.rl.a2_tgi_model import A2ImpulseModel
from .learning import VisualLearner
from .policy import VisualActor

FORMAT = "a2_super_visual_mimic_tgi_v1"


def balanced_lanes(rows, absolute, n):
    """固定物理槽位的前半为运动分支。想象采样交错，保证每个偶数微批也对半。"""
    branch = torch.arange(len(rows), device=rows.device) % 2
    return rows % (n // 2) + branch * (n // 2), absolute


def atomic_save(path, data):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    tmp.replace(path)


class HostReplay(Replay):
    """仅将持久回放移到主存，保留原计算设备的采样随机流、完整精度和快照布局。"""

    def __init__(self, spec, num_envs, capacity, device, history_storage="full"):
        super().__init__(spec, num_envs, capacity, "cpu", history_storage)
        self.compute_device = torch.device(device)

    def _sample_positions(self, batch, horizon, device_indices, *, policy=False):
        if device_indices:
            raise ValueError("Host replay requires eager indexing")
        # 与 Replay 同一随机流、同一调用次序；一次同步将抽中的行号和时间带回主存。
        source = SimpleNamespace(device=self.compute_device, num_envs=self.num_envs, clock=self.clock,
                                 size=self.size, policy_size=self.policy_size)
        rows, times = Replay._sample_positions(source, batch, horizon, False, policy=policy)
        return torch.stack((rows, times)).cpu().unbind(0)

    def sample_seeds(self, batch, *, device_indices=False):
        seed = super().sample_seeds(batch, device_indices=device_indices)
        return Seed(seed.state.map(lambda x: x.to(self.compute_device)), seed.history.to(self.compute_device))


def model_batch(runner, pd=None):
    replay = runner.replay
    batch = runner.config.wm_batch - (pd.size if pd is not None else 0)
    cfg = SimpleNamespace(wm_window=runner.config.wm_window, wm_batch=batch)
    # 复用原有 TGI 终态与跨回合掩码规则，主存模式只传输命中窗口。
    source = SimpleNamespace(task=runner.task, config=cfg, replay=replay,
                             device=replay.device, _final_states=runner._final_states)
    window = A2ModelUpdates._model_batch(source)
    if pd is not None:
        window = Window.concatenate([window, pd.sample(replay.device)])
    if isinstance(replay, HostReplay):
        def transfer(x):
            return x.to(replay.compute_device)
        window = Window(window.initial.map(transfer), transfer(window.actions), window.targets.map(transfer),
                        transfer(window.valid), transfer(window.terminated))
    return window


class Runner:
    def __init__(self, env, config, *, microbatch=64, cpu_replay=False):
        self.env, self.task, self.device = env, env.task, env.device
        self.config = config
        spec = self.task.spec
        if microbatch < 2 or microbatch % 2 or config.imag_batch % 2:
            raise ValueError("Expected positive even imagination batches for both policies")
        self.actor = VisualActor(spec, config).to(env.device)
        self.initial_bias = self.actor.initialize_pose(
            self.task.bank.qpos[:, 0, 7:], self.task.default_joint_pos, self.task.tgi_geometry.scale).tolist()
        self.critic = Critic(spec.privileged_dim, config.critic_hidden).to(env.device)
        self.model = A2ImpulseModel(self.task, config.wm_hidden).to(env.device)
        replay_type = HostReplay if cpu_replay else Replay
        self.replay = replay_type(spec, env.n, config.replay_capacity, env.device, history_storage="full")
        self._final_states = torch.zeros_like(self.replay.states.data)
        self.replay.policy_positions = lambda rows, steps: balanced_lanes(rows, steps, env.n)
        execution = ExecutionConfig(imag_microbatch=microbatch, critic_microbatch=512, wm_compile=False,
                                    cuda_graph=False, fused_adam=env.device.type == "cuda",
                                    replay_history_storage="full")
        self.learner = VisualLearner(self.task, self.actor, self.model, self.critic, config, execution)
        self.learner.actor_frozen_until = config.warmup_iterations + config.critic_warmup_iterations
        self.iteration = 0
        self.pd = None

    def attach_pd(self, pd, *, first_time):
        pd.prepare(self.model)
        if first_time:
            pd.add_statistics(self.model, self.model.in_norm.count.clone())
        self.pd = pd

    def calibrate(self, steps):
        """仅更新模型及其优化器，保留课程、环境、策略、价值、回放游标和后续采样随机流。"""
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            # 额外取样与原训练流分开，多段校准也使用不同随机序列。
            seed = int(self.learner.model_updates)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            for i in range(steps):
                self.model.last_errors.zero_()
                metrics = self.learner.fit_model(model_batch(self, self.pd))
                if metrics["wm_skipped"]:
                    raise FloatingPointError("Nonfinite calibration update")
                yield dict(calibration_step=i + 1, iteration=self.iteration,
                           model_updates=int(self.learner.model_updates), actor_updates=int(self.learner.actor_updates),
                           critic_updates=int(self.learner.critic_updates),
                           physical_steps=self.replay.clock * self.env.n,
                           leg_peak_mse=float(self.model.last_errors[-1]),
                           **{k: v.item() for k, v in metrics.items()})

    @torch.no_grad()
    def collect(self):
        env, task, cfg = self.env, self.task, self.config
        rewards = {}
        courses = torch.zeros(8, dtype=torch.long, device=self.device)
        failures = courses.new_zeros(len(Failure))
        for _ in range(cfg.collect_steps):
            state, history = env.state, env.history
            visual = task.branch(state).bool()
            action = self.actor(history, task.map_tensor(state), task.reference(state), visual)
            action += cfg.action_noise * torch.randn_like(action)
            final, terms, done = env.step(action)
            statistics = self.model.prepare_statistics(state, action, final)
            torch._assert_async(torch.stack([s.finite for s in statistics]).all(), "Invalid TGI statistics")
            self.model.apply_statistics(statistics)
            if self.pd is not None:
                self.pd.add_statistics(self.model, statistics[0].count)
            self._final_states[self.replay.clock % self.replay.capacity].copy_(final.data)
            self.replay.add(state, history, action, EnvStep(final, env.state, sum(terms.values()), done,
                                                           torch.zeros_like(done), env.rows))
            for name, value in terms.items():
                rewards[name] = rewards.get(name, 0) + value.mean()
            courses.scatter_add_(0, task.course(state) + 4 * visual.long(), torch.ones_like(env.rows))
            failures.scatter_add_(0, task.route(final)[:, M.FAIL].long(), done.long())
        metrics = {f"reward/{k}": v / cfg.collect_steps for k, v in rewards.items()}
        metrics["successes"] = failures[Failure.NONE]
        metrics.update({f"failure/{f.name}": failures[f] for f in Failure if f != Failure.NONE})
        return dict(metrics, course_steps=courses.reshape(2, 4))

    def train_iteration(self):
        self.iteration += 1
        i, cfg, learner = self.iteration, self.config, self.learner
        learner.schedule(i)
        metrics = self.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.monotonic()
        self.model.last_errors.zero_()
        for _ in range(cfg.wm_updates):
            # 复用原 A2 TGI 的均匀开环窗口，终止当拍取真实终态，不跨入重置帧。
            window = model_batch(self, self.pd)
            for name, value in learner.fit_model(window).items():
                metrics[name] = metrics.get(name, 0) + value / cfg.wm_updates
        names = ("state_mse", "force_mse", "load_bce", "end_force_mse", "end_contact_bce", "leg_peak_mse")
        metrics.update(zip(names, self.model.last_errors / cfg.wm_updates, strict=True))
        if i > cfg.warmup_iterations:
            seed = self.replay.sample_seeds(cfg.imag_batch)
            metrics.update(learner.improve(seed, freeze_actor=i <= learner.actor_frozen_until))
        metrics.update(iteration=i, physical_steps=self.replay.clock * self.env.n,
                       model_updates=learner.model_updates, actor_updates=learner.actor_updates,
                       critic_updates=learner.critic_updates, nonfinite_steps=learner.nonfinite_steps)
        result = {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in metrics.items()}
        result["update_seconds"] = time.monotonic() - start
        return result

    def replay_state(self):
        r = self.replay
        return dict(states=r.states.data, final_states=self._final_states, actions=r.actions, histories=r.histories,
                    done=r.done, terminated=r.terminated)

    def save(self, output, experiment):
        # 每个保存点仅归档感知策略，完整回放仅保留最近一次，原子替换确保意外退出可续。
        common = dict(format=FORMAT, iteration=self.iteration, config=asdict(self.config),
                      spec=asdict(self.task.spec), experiment=experiment)
        atomic_save(output / f"model_{self.iteration}.pt",
                    dict(common, perception=self.actor.perception.state_dict()))
        atomic_save(output / "latest.pt", dict(common, actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    model=self.model.state_dict(), learner=self.learner.state_dict(), rollout=self.env.snapshot(),
                    replay=self.replay_state(), clock=self.replay.clock))

    def save_calibration(self, original, output, experiment):
        # 未更新部分逐字沿用原始快照，避免仿真恢复时 forward 对传感器缓冲的影响。
        saved = torch.load(original, map_location="cpu", weights_only=True, mmap=True)
        updated = self.learner.state_dict()
        for name in ("model", "model_updates"):
            saved["learner"][name] = updated[name]
        saved.update(model=self.model.state_dict(), experiment=experiment)
        atomic_save(output / "latest.pt", saved)

    def resume(self, path, experiment, *, calibrating=False):
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        expected = experiment.copy()
        first_time = calibrating and "pd_windows" not in data["experiment"]
        if first_time:
            del expected["pd_windows"]
        if (data["format"] != FORMAT or "rollout" not in data or data["experiment"] != expected
                or data["config"] != asdict(self.config) or data["spec"] != asdict(self.task.spec)):
            raise ValueError("Resume requires matching training checkpoint, expert bank and settings")
        self.actor.load_state_dict(data["actor"])
        self.critic.load_state_dict(data["critic"])
        self.model.load_state_dict(data["model"])
        self.learner.load_state_dict(data["learner"])
        self.learner.nonfinite_steps = data["learner"]["nonfinite_steps"]
        # 逐张量复制回放，避免在显存建立第二份全量缓存。
        for name, tensor in self.replay_state().items():
            tensor.copy_(data["replay"][name])
        self.replay.clock = int(data["clock"])
        self.replay.size = min(self.replay.clock, self.replay.capacity)
        self.iteration = int(data["iteration"])
        if self.replay.clock != self.iteration * self.config.collect_steps:
            raise ValueError("Inconsistent replay cursor")
        from torch.utils._pytree import tree_map_only
        self.env.resume(tree_map_only(torch.Tensor, lambda x: x.to(self.device), data["rollout"]))
        return first_time
