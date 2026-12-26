# Copyright (c) 2026-2027 zh
# Copyright (c) 2026 ETH Zurich, MIT 许可证见 agents/supermimic/LICENSE_TGI
"""将 TGI 7dc5dbe 的 tgi_anymal/training/trainer.py::policy_update 接入 A2 历史策略。"""

from dataclasses import dataclass

import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.sensor.sensor_context import SensorContext
from mjlab.sim.sim_data import WarpBridge
from torch import Tensor

from agents.supermimic.imagine import ImaginedData
from agents.supermimic.interfaces import TaskState, append_history

from ..mdp import a2_perception as lidar
from ..mdp.reference_state import CONTACT_FOUND, JOINT_OFFSET
from ..mdp.state_spec import ELAPSED_TIME, JOINT_NAMES
from .a2_scan_learner import A2Imagination


# 上游 training/config.py 与 mdp/interface.py 中的默认值。
PG_EVENT, IMAG_NOISE, LR_COEF, SYM_COEF = .3, .2, .1, 2.
XY_DRIFT, Z_DRIFT = .05, .05


@dataclass
class TGIData(ImaginedData):
    targets: Tensor
    tgi_metrics: dict[str, Tensor]

    def critic_samples(self, targets):
        # 终止当拍仍有有效目标，之后的状态不参与价值拟合。
        valid = self.survivals[:, :-1] > 0
        return self.features[:, :-1][valid], targets[valid]

    def extra_metrics(self):
        return self.tgi_metrics


def _swap(x, width):
    """FL、FR、RL、RR 按前后腿分别交换左右。"""
    return x.unflatten(-1, (2, 2, width)).flip(-2).flatten(-3)


def mirror_joints(x):
    return _swap(x, 3) * x.new_tensor([-1., 1., 1.] * 4)


def mirror_history(x):
    """A2 五帧统一反射。对角小跑左右交换后，相位要同步平移半个周期。"""
    if x.shape[-1] == 254:
        # 无步态相位和路线提示的直接策略，补齐后共用同一反射。
        padded = torch.cat((x[..., :45], torch.zeros_like(x[..., :5]), x[..., 45:]), -1)
        reflected = mirror_history(padded)
        return torch.cat((reflected[..., :45], reflected[..., 50:]), -1)
    angular, gravity, q, qd, prev, cmd, phase, route, feet, heights, valid, age = x.split(
        (3, 3, 12, 12, 12, 3, 2, 3, *lidar.OBS_TERMS), dim=-1)

    def patch(values):
        return _swap(values, 25).unflatten(-1, (4, 5, 5)).flip(-1).flatten(-3)

    return torch.cat((angular * x.new_tensor([-1., 1., -1.]), gravity * x.new_tensor([1., -1., 1.]),
                      mirror_joints(q), mirror_joints(qd), mirror_joints(prev), cmd * x.new_tensor([1., -1., -1.]),
                      -phase, route * x.new_tensor([-1., 1., -1.]), _swap(feet, 2) * x.new_tensor([1., -1.] * 4),
                      patch(heights), patch(valid), age), dim=-1)


def explore(actor, history, noise):
    """真实与想象用同一残差边界，似然比在裁剪前高斯分布上计算。"""
    mu = actor(history)
    base = actor.corrected_base(history)
    fraction = actor.residual_fraction(history)
    limit = actor.residual_limit * fraction
    sigma = IMAG_NOISE * fraction.detach()
    raw = mu + noise * sigma
    logp = -.5 * ((raw.detach() - mu) / sigma).square().sum(-1)
    return raw.clamp(min=base - limit, max=base + limit), logp


def touchdown_event(previous, current, unsupported):
    return ((current * (1 - previous) * unsupported).amax(-1) > PG_EVENT)


def grounded_returns(r, d, values, event, gamma, lam):
    """仅路径梯度在危险触地处用 V 自举，价值目标和似然比仍使用全部步。"""
    # 分别累积奖励和自举，便于按与旧日志一致的单位记录。
    reward, bootstrap = r[:, -1], gamma * (1 - d[:, -1]) * values[:, -1]
    for t in range(r.shape[1] - 2, -1, -1):
        discount = gamma * (1 - d[:, t])
        reward = r[:, t] + discount * torch.where(event[:, t], 0., reward)
        bootstrap = discount * torch.where(event[:, t], values[:, t + 1], bootstrap)
    with torch.no_grad():
        tail = values[:, -1]
        targets = torch.empty_like(r)
        for t in range(r.shape[1] - 1, -1, -1):
            tail = r[:, t] + gamma * (1 - d[:, t]) * ((1 - lam) * values[:, t + 1] + lam * tail)
            targets[:, t] = tail
    return reward, bootstrap, targets


def scan_groups(state, dt):
    """每段想象仅按初始回合时钟分组一次，漏帧也按原定时钟重扫。"""
    period = round(lidar.SCAN_PERIOD / dt)
    phase = (-torch.round(state.memory[:, ELAPSED_TIME] / dt).long()).remainder(period)
    return phase.argsort().split(phase.bincount(minlength=period).tolist())


class ImaginedLidar:
    """复用真实双雷达、地形与机腿遮挡。预测 qpos、加速结构及扫描结果均与真实环境隔离。"""

    def __init__(self, task, capacity):
        self.task = task
        device = str(task.device)
        compiled = task.tgi_mj_model
        self.model = task.simulation_model.struct
        self.sensor = lidar.a2_lidar_sensors()[0].build()
        self.scene = {"a2_lidar": self.sensor}
        self.ids = torch.arange(capacity, device=device)
        self.joints = [int(compiled.joint("robot/" + name).qposadr[0]) for name in JOINT_NAMES]
        with wp.ScopedDevice(device):
            # 只运行正运动学及射线查询，无需分配物理接触和约束工作区。
            self.data = mjwarp.make_data(compiled, nworld=capacity, nconmax=1, njmax=1)
            self.qpos = wp.to_torch(self.data.qpos)
            self.sensor.initialize(compiled, task.simulation_model, WarpBridge(self.data), device)
            self.ctx = SensorContext(compiled, self.model, self.data, [], [self.sensor], device)

    @torch.no_grad()
    def capture(self, state, indices):
        task = self.task
        memory = state.memory[:, task.map_memory].detach().clone()
        stream = wp.stream_from_torch(torch.cuda.current_stream(task.device)) if self.qpos.is_cuda else None
        with wp.ScopedStream(stream):
            for rows in indices.split(self.data.nworld):
                sample = state.index(rows)
                qpos = self.qpos[:len(rows)]
                qpos[:, :3] = task.world_position(sample)
                qpos[:, 3:7] = sample.physical[:, task.root_quat]
                qpos[:, self.joints] = sample.physical[:, JOINT_OFFSET] + task.default_joint_pos
                mjwarp.kinematics(self.model, self.data)
                self.ctx.prepare()
                mjwarp.refit_bvh(self.model, self.data, self.ctx.render_context)
                self.sensor.raycast_kernel(self.ctx.render_context)
                self.ctx.finalize()
                task.capture_lidar(self, sample, self.ids[:len(rows)])
                memory[rows] = sample.memory[:, task.map_memory]
        return memory


def replace_map(state, slot, snapshot):
    memory = torch.cat((state.memory[:, :slot.start], snapshot, state.memory[:, slot.stop:]), -1)
    return TaskState(state.physical, memory, state.command, state.context)


def drifted_frame(task, state, drift):
    """每条轨迹固定配准误差，仅改变读图坐标，保留 A2 的观测噪声与未知格。"""
    slot = task.map_memory
    snapshot = state.memory[:, slot].detach().clone()
    snapshot[:, -5:-3] -= lidar.yaw_transform(drift[:, :2], snapshot[:, -2])
    snapshot[:, -3] += drift[:, 2]
    frame = task.observe(replace_map(state, slot, snapshot), noisy=True)
    # 落点网络由真实触地标签单独训练，禁止策略通过其输出更新它。
    prop, centers, patches = frame.split((frame.shape[-1] - 209, 8, 201), dim=-1)
    return torch.cat((prop, centers.detach(), patches), -1)


class TGIImagination(A2Imagination):
    def __init__(self, task, actor, model, critic, config):
        super().__init__(task, actor, model, critic, config)
        if task.spec.observation_dim != 259 or not task.cfg.terrain.trot_course:
            raise ValueError("TGI requires the A2 trot phase, route and dual-lidar observation")
        self.lidar = None

    sample_action = staticmethod(explore)

    def outcome(self, state, action, predicted, base_clearance, history):
        failure = 1. - (1. - self.task.soft_termination(predicted)) * torch.sigmoid(base_clearance / .005)
        reward = self._reward(state, action, predicted, failure, history)
        timeout = ((predicted.memory[:, ELAPSED_TIME] / self.task.dt).round()
                   >= round(self.task.cfg.env.episode_length_s / self.task.dt))
        stalled = predicted.memory[:, self.task.stall_memory.stop - 1] >= round(3. / self.task.dt)
        return reward, torch.where(stalled, 1., failure), timeout, False

    def lambda_returns(self, data):
        return data.targets

    def rollout(self, seed, horizon=None):
        cfg = self.config
        horizon = cfg.horizon if horizon is None else horizon
        state, history = seed.state, seed.history
        batch = history.shape[0]
        groups = scan_groups(state, self.task.dt)
        if self.lidar is None:
            self.lidar = ImaginedLidar(self.task, min(batch, 128))
        drift = (2 * torch.rand(batch, 3, device=history.device) - 1) * history.new_tensor([XY_DRIFT, XY_DRIFT, Z_DRIFT])
        features = [self.task.privileged(state)]
        observations, rewards, failures, logps, events, timeouts = [], [], [], [], [], []
        for t in range(horizon):
            observations.append(history.detach())
            action, logp = self.sample_action(self.actor, history, torch.randn_like(history[:, -1, :12]))
            logps.append(logp)
            predicted, unsupported, base_clearance = self.model.transition(state, action)
            events.append(touchdown_event(state.physical[:, CONTACT_FOUND],
                                          predicted.physical[:, CONTACT_FOUND], unsupported))
            reward, failure, timeout, boundary = self.outcome(state, action, predicted, base_clearance, history)
            events[-1] = events[-1] | boundary
            rewards.append(reward)
            failures.append(failure)
            timeouts.append(timeout)
            features.append(self.task.privileged(predicted))
            state = predicted
            if t + 1 < horizon:
                due = groups[(t + 1) % len(groups)]
                if len(due):
                    state = replace_map(state, self.task.map_memory, self.lidar.capture(state, due))
                history = append_history(history, drifted_frame(self.task, state, drift))

        r, d, event = (torch.stack(items, 1) for items in (rewards, failures, events))
        features = torch.stack(features, 1)
        values = self.critic(features)
        # 时限截断保留终态价值，停滞和物理失败则不给终态自举。
        timeout = torch.stack(timeouts, 1)
        immediate = r + cfg.gamma * (1 - d) * timeout * values[:, 1:]
        d = torch.where(timeout, 1., d)
        discounted, bootstrap, targets = grounded_returns(immediate, d, values, event, cfg.gamma, cfg.lam)
        with torch.no_grad():
            survival = torch.cat((torch.ones_like(d[:, :1]), (1 - d).cumprod(1)), 1)
            advantage = targets - values[:, :-1]
            valid = survival[:, :-1] > 0
            live = advantage[valid]
            advantage = (advantage - live.mean()) / (live.std(correction=int(live.numel() > 1)) + 1e-6)
        lr = (survival[:, :-1] * torch.stack(logps, 1) * advantage).mean(1)
        obs = torch.cat(observations)[valid.T.reshape(-1)]
        indices = torch.randint(0, len(obs), (min(4096, len(obs)),), device=obs.device)
        sampled = obs[indices]
        sym_loss = (self.actor(mirror_history(sampled)) - mirror_joints(self.actor(sampled))).square().mean()
        objective = discounted + bootstrap + LR_COEF * lr - SYM_COEF * sym_loss
        metrics = {"tgi/event_share": event[valid].float().mean(), "tgi/sym_loss": sym_loss.detach(),
                   "tgi/lr_objective": lr.detach().mean(), "tgi/scan_coverage": lidar.patch_coverage(obs[:, -1])}
        return TGIData(objective, r.detach(), d.detach(), features.detach(), survival[:, -1],
                       discounted.detach(), bootstrap.detach(), survival, targets, metrics)
