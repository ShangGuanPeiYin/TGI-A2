# Copyright (c) 2026-2027 zh
"""真实 MjLab 接触和 TGI 预测共用往返任务，重置仅由采集端执行。"""

from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv

from agents.supermimic.interfaces import TaskState, append_history
from ..go2_supermimic.config.robots import config_for_robot
from ..go2_supermimic.go_supermimic_env_cfg import make_go2_supermimic_env_cfg, TGI_BODIES
from ..go2_supermimic.mdp import a2_perception as lidar
from ..go2_supermimic.mdp.gait_rewards import gait_phase
from ..go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from ..go2_supermimic.mdp.reference_state import CONTEXT_COM
from ..go2_supermimic.mdp.state_spec import (
    CONTEXT_DIM, CONTEXT_DYNAMICS, CONTEXT_ORIGIN, CONTEXT_ENCODER_BIAS, CONTEXT_FRICTION, ELAPSED_TIME,
    PREVIOUS_ACTION,
)
from ..go2_supermimic.rl.a2_tgi_geometry import Geometry
from ..go2_supermimic.rl.transition_adapter import _tgi_body_forces
from .route import M, Phase, advance, initial, guidance, rewards
from .terrain import Curriculum, FLIGHTS, Map, Surface


PHYSICS = ("qpos", "qvel", "ctrl", "qacc_warmstart", "time")


class StairGeometry(Geometry):
    first_stair_column = 0


class Task(Go2ReferenceTaskModel):
    def __init__(self, *args, training=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.training = training
        # 初始落点头与未拟合的名义足点一致，避免首次在线更新切入随机预测。
        head = self.foothold_predictor.normalized.model.net[-1]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(self.foothold_predictor.nominal_xy.flatten())
        # 保留兼容的前 227 项，在往返状态、相对位置与航向之后追加相位。
        self.eth = self.cfg.experiment.eth_residual
        self.spec = replace(self.spec, memory_dim=self.spec.memory_dim+len(M),
                            privileged_dim=252 if self.eth else 250,
                            semantic_id="a2_round_trip_eth_v3" if self.eth else "a2_round_trip_v2",
                            model_id="a2_roundtrip_eth_tgi_v3" if self.eth else "a2_roundtrip_tgi_v2")
        self.cfg.env.num_privileged_obs = self.cfg.env.num_critic_obs = self.spec.privileged_dim

    def privileged(self, state):
        xy = state.physical[:, 70:72] - state.context[:, CONTEXT_ORIGIN][:, :2]
        features = torch.cat((self.physical_features(state)[:, :-3], state.memory[:, PREVIOUS_ACTION],
                              state.command, self.terrain_scan(state), self.simulation_context(state),
                              self.route(state), xy, state.physical[:, 72:73]), -1)
        if self.eth:
            phase = 2 * torch.pi * gait_phase(state, self.dt, self.cfg.reward.gait.period)
            features = torch.cat((features, phase.sin()[:, None], phase.cos()[:, None]), -1)
        return features

    def observe(self, state, *, noisy=False):
        frame = super().observe(state, noisy=noisy)
        if not self.eth:
            return frame
        # V6 倒退出生朝 -x。原梯返回朝 +x，等价把 V6 的世界坐标旋转半圈。
        # 角误差仍为 -yaw，仅路线横偏翻转。换向时旧帧保留原来的指令和方向。
        lateral = torch.where(state.command[:, :1] < 0, -frame[:, 49:50], frame[:, 49:50])
        return torch.cat((frame[:, :49], lateral, frame[:, 50:]), -1)

    @staticmethod
    def route(state):
        return state.memory[:, -4-len(M):-4]

    def start(self, physical, context, layout, speeds, *, top_return=None):
        memory = physical.new_zeros(len(physical), self.spec.memory_dim)
        memory[:, self.map_memory] = lidar.UNKNOWN
        memory[:, self.map_memory.stop-1] = -1.
        memory[:, -4:] = lidar.supporting_feet(physical)
        memory[:, -4-len(M):-4] = initial(layout, speeds, self.dt, top_return=top_return)
        if self.eth:
            context[:, CONTEXT_DIM] = physical[:, 71]
        cmd = guidance(memory[:, -4-len(M):-4], physical, context[:, CONTEXT_ORIGIN], eth=self.eth)
        return TaskState(physical, memory, cmd, context)

    def scan_due(self, time, memory, snapshot):
        # 只按控制拍调度，避免长回合浮点秒相减在倒退阶段丢帧。
        tick = (time/self.dt).round().long()
        valid = (snapshot[:, :lidar.GRID_CELLS] != lidar.UNKNOWN).sum(1) >= 2
        return (tick.remainder(round(lidar.SCAN_PERIOD/self.dt)) == 0) & valid

    def advance(self, state, action, next_physical, *, contact_times=None):
        memory = state.memory.clone()
        memory[:, PREVIOUS_ACTION] = action
        memory[:, ELAPSED_TIME] = (self.route(state)[:, M.CLOCK]+1)*self.dt
        memory[:, -4:] = lidar.support_latch(next_physical, self.support_latch(state))
        next_state = TaskState(next_physical, memory, state.command, state.context)
        with torch.no_grad():
            clearance = self.tgi_geometry.base_clearance(self.generalized_state(next_state))
            origin = state.context[:, CONTEXT_ORIGIN]
            updated = advance(self.route(state), next_physical, origin, self.dt, clearance,
                              terminate_contact=not self.training)
            self.route(next_state).copy_(updated)
            next_state.command.copy_(guidance(updated, next_physical, origin, eth=self.eth,
                                              previous=state.command[:, 0]))
        return next_state


class Environment:
    def __init__(self, n, device, seed, *, flights=FLIGHTS, speeds=None, noisy=False, controlled=False,
                 condition="clean", practice=False, eth=True, training=False, top_return_frac=0.):
        if not 0. <= top_return_frac < 1.:
            raise ValueError("top_return_frac must be in [0, 1)")
        if top_return_frac > 0. and not training:
            raise ValueError("top_return_frac is only permitted during training")
        self.device = torch.device(device)
        self.num_envs = n
        self.n, self.speeds, self.noisy = n, speeds, noisy
        self.flights = tuple(flights)
        self.curriculum = Curriculum()
        self.practice = practice
        self.training = training
        self.top_return_frac = float(top_return_frac)
        self.samples = {}
        self.cfg = cfg = config_for_robot("a2")
        cfg.env.num_envs, cfg.env.seed = n, seed
        cfg.env.num_obs_history = 5
        cfg.env.episode_length_s = 600.
        cfg.experiment.actor_phase = cfg.experiment.route_tracking = cfg.experiment.eth_residual = eth
        cfg.terrain.tgi = True
        cfg.terrain.patch_size_m = (32., 8.)
        cfg.terrain.field_half_m = 16.5
        cfg.terrain.field_cache_dir = "logs/heightfields/a2_roundtrip"
        cfg.terrain.core_rows, cfg.terrain.num_cols = len(flights), 1
        cfg.reset.base_offset["pose_range"]["x"] = (0., 0.)
        cfg.noise.add_noise = noisy
        if condition == "offset":
            cfg.reset.base_offset["pose_range"].update(y=(-.20, .20), yaw=(-.20, .20))
        elif condition == "low_friction":
            cfg.domain_randomization.friction_range = (.30, .45)
        if controlled:
            cfg.domain_randomization.enabled = False
            cfg.reset.base_offset["pose_range"] = {}
            cfg.reset.joint_offset = {"position_range": (0., 0.), "velocity_range": (0., 0.)}
        lidar.configure_perception(cfg)
        terrain = Map(cfg.terrain, flights)
        native = make_go2_supermimic_env_cfg(cfg, terrain_map=terrain)
        native.terminations = {}
        self.raw = raw = ManagerBasedRlEnv(cfg=native, device=str(device))
        try:
            terrain.bind(raw.scene.terrain.terrain_origins)
            self.origins = terrain.origins[:, 0]
            self.layouts = torch.tensor([(f.count, f.rise, f.tread) for f in flights],
                                        dtype=torch.float32, device=device)
            surface = Surface(raw.sim.mj_model, device, terrain)
            self.robot = data = raw.scene["robot"].data
            self.task = task = Task(cfg, data.default_joint_pos[0], data.soft_joint_pos_limits[0],
                                    surface, device=device, training=training)
            cfg.env.num_privileged_obs = cfg.env.num_critic_obs = task.spec.privileged_dim
            task.bind_env(raw)
            task.tgi_geometry = StairGeometry(task)
            self.foot_id = raw.sim.mj_model.geom("robot/FL_foot_collision").id
            self.base_ipos = torch.tensor(raw.sim.mj_model.body_ipos[task.base_body_id], device=device)
            names = raw.scene["tgi_body_contact"].primary_names
            self.order = torch.tensor([names.index(name) for name in TGI_BODIES], device=device)
            self.ids = torch.arange(n, device=device)
            self.rows = torch.zeros(n, dtype=torch.long, device=device)
            self.state = None
        except BaseException:
            raw.close()
            raise

    def close(self):
        self.raw.close()

    @torch.no_grad()
    def reset(self, ids=None, *, rows=None):
        ids = self.ids if ids is None else ids
        explicit_rows = rows is not None
        if rows is None:
            if len(self.layouts) == 1:
                rows = torch.zeros_like(ids)
            elif self.flights == FLIGHTS:
                # 固定环境槽位按课程权重静态分层，防止长寿命平地回合挤占楼梯采样。
                cdf = self.curriculum.weights(self.device).cumsum(0)
                cdf = cdf / cdf[-1]
                rows = torch.bucketize((ids.float() + .5) / self.n, cdf)
            else:
                # 受限回放场景的自动重置只在其实际地形中采样。
                rows = torch.randint(len(self.flights), (len(ids),), device=self.device)
        self.rows[ids] = rows
        layout = self.layouts[rows]
        origin = self.origins[rows]
        edge = (layout[:, 0]-1).clamp_min(0)*layout[:, 2]/2
        if not explicit_rows and self.top_return_frac > 0.:
            top_return = (layout[:, 0] > 0) & (torch.rand(len(ids), device=self.device) < self.top_return_frac)
        else:
            top_return = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        spawn = origin.clone()
        spawn[:, 0] += torch.where(top_return, edge + 1., -edge - 2.)
        spawn[:, 2] += torch.where(top_return, layout[:, 0]*layout[:, 1], 0.)
        self.raw.scene.terrain.env_origins[ids] = spawn
        self.raw.reset(env_ids=ids)
        task = self.task
        physical = task.read_physical(self.raw)[ids]
        context = physical.new_zeros(len(ids), task.spec.context_dim)
        sim = self.raw.sim.model
        friction, ipos = sim.geom_friction, sim.body_ipos
        context[:, CONTEXT_FRICTION] = (friction[ids, self.foot_id, 0] if friction.ndim == 3
                                        else friction[self.foot_id, 0])
        context[:, CONTEXT_COM] = (ipos[ids, task.base_body_id] if ipos.ndim == 3
                                   else ipos[task.base_body_id]) - self.base_ipos
        context[:, CONTEXT_ENCODER_BIAS] = self.robot.encoder_bias[ids]
        context[:, CONTEXT_DYNAMICS] = task.dynamics_context(ids)
        context[:, CONTEXT_ORIGIN] = origin
        speeds = (physical.new_tensor(self.speeds).expand(len(ids), 2) if self.speeds is not None else
                  physical.new_tensor([.20, .18]) + torch.randint(2, (len(ids), 2), device=self.device)
                  * physical.new_tensor([.05, .04]))
        current = task.start(physical, context, layout, speeds, top_return=top_return)
        task.capture_lidar(self.raw, current, ids)
        history = task.observe(current, noisy=self.noisy)[:, None].repeat(1, 5, 1)
        if self.state is None:
            self.state, self.history = current, history
        else:
            self.state.data[ids] = current.data
            self.history[ids] = history
        return self.history

    @torch.no_grad()
    def step(self, action):
        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite action")
        self.raw.step(action)
        task = self.task
        final = task.advance(self.state, action, task.read_physical(self.raw))
        scene = self.raw.scene
        forces = _tgi_body_forces(scene["feet_ground_contact"].data.force_history,
                                  scene["tgi_body_contact"].data.force_history, self.order)
        final.context[:, -39:] = forces.flatten(1)
        task.capture_lidar(self.raw, final, slice(None))
        terms = rewards(task, self.state, action, final)
        route = task.route(final)
        done = (route[:, M.FAIL] > 0) | (route[:, M.PHASE] == Phase.SUCCESS)
        previous = task.route(self.state)
        self.history = append_history(self.history, task.observe(final, noisy=self.noisy))
        self.state = final.detached_clone()
        if self.practice:
            self.remember(previous, route, done)
        ids = done.nonzero().flatten()
        if ids.numel():
            self.reset(ids)
            if self.practice:
                self.revisit(ids)
        return final, terms, done

    def practice_fields(self):
        # 每个仿真行的启动域随机化不同，禁止跨行借用历史或接触姿态。
        return dict(state=self.state.data, history=self.history, elapsed=self.raw.episode_length_buf,
                    **{k: getattr(self.raw.sim.data, k)[:] for k in PHYSICS})

    def remember(self, previous, current, done):
        """仅采集真实到达、至少两足承重的入口、中段、返程顶缘或出口状态。"""
        count = current[:, M.COUNT]
        midway = (count/2).ceil()
        local_x = self.state.physical[:, 70] - self.state.context[:, CONTEXT_ORIGIN.start]
        event = ((previous[:, M.PHASE] != current[:, M.PHASE])
                 & ((current[:, M.PHASE] == Phase.PLATFORM) | (current[:, M.PHASE] == Phase.RETURN)
                    | (current[:, M.PHASE] == Phase.EXIT)))
        event |= (current[:, M.PHASE] == Phase.RETURN) & (local_x <= current[:, M.EDGE] + .8)
        for counter in (M.UP, M.DOWN):
            event |= ((current[:, counter] != previous[:, counter])
                      & ((current[:, counter] == 1) | (current[:, counter] == midway)))
        valid = event & (count > 0) & ~done & (lidar.supporting_feet(self.state.physical).sum(1) >= 2)
        if not valid.any():
            return
        fields = self.practice_fields()
        if not self.samples:
            self.samples = {k: torch.zeros_like(v) for k, v in fields.items()}
            self.samples["row"] = torch.full_like(self.rows, -1)
        # 同一行只存一个候选，避免长梯多次落地把入口样本全部覆盖。
        use = valid & ((self.samples["row"] != self.rows) | (torch.rand(self.n, device=self.device) < .33))
        self.samples["row"][use] = self.rows[use]
        for key, tensor in fields.items():
            self.samples[key][use] = tensor[use]

    def revisit(self, ids):
        if not self.samples:
            return
        eligible = self.samples["row"][ids] == self.rows[ids]
        selected = ids[eligible & (torch.rand(len(ids), device=self.device) < .35)]
        if selected.numel():
            for key, tensor in self.practice_fields().items():
                tensor[selected] = self.samples[key][selected]
            self.raw.sim.forward()
            self.raw.sim.sense()

    def snapshot(self):
        """在完整控制拍边界保存，不保存与物理解算无关的渲染缓冲。"""
        sim = self.raw.sim
        return dict(practice=self.practice, training=self.training, top_return_frac=self.top_return_frac,
                    samples=self.samples, layouts=self.layouts, rows=self.rows, history=self.history, state=self.state.data,
                    widths=self.state.widths, elapsed=self.raw.episode_length_buf,
                    common_step=self.raw.common_step_counter, cpu_rng=torch.get_rng_state(),
                    device_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                    physics={k: getattr(sim.data, k).clone() for k in PHYSICS})

    @torch.no_grad()
    def resume(self, snapshot):
        if not torch.equal(snapshot["layouts"], self.layouts) or snapshot["rows"].shape != self.rows.shape:
            raise ValueError("Resume requires matching terrain and environment count")
        if (snapshot["practice"], snapshot["training"], snapshot["top_return_frac"]) != (
                self.practice, self.training, self.top_return_frac):
            raise ValueError("Resume requires matching practice and training mode")
        self.samples = snapshot["samples"]
        self.reset(rows=snapshot["rows"])
        state = TaskState.from_flat(snapshot["state"], snapshot["widths"])
        # 仅核对固定的物理域随机化。原回合出生中线随快照一并恢复。
        if self.state.widths != state.widths or not torch.equal(
                state.context[:, :CONTEXT_DIM], self.state.context[:, :CONTEXT_DIM]):
            raise ValueError("Resume dynamics or observation layout changed")
        sim = self.raw.sim
        for key, tensor in snapshot["physics"].items():
            getattr(sim.data, key).copy_(tensor)
        sim.forward()
        sim.sense()
        self.raw.episode_length_buf.copy_(snapshot["elapsed"])
        self.raw.common_step_counter = snapshot["common_step"]
        self.state = state.detached_clone()
        self.history = snapshot["history"].clone()
        torch.set_rng_state(snapshot["cpu_rng"].cpu())
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(snapshot["device_rng"].cpu(), self.device)
