# Copyright (c) 2026-2027 zh
"""A2 双分支物理采样。真实关节接口与专家共享碰撞几何和电机时序。"""

import torch
from mjlab.envs import ManagerBasedRlEnv

from agents.supermimic.interfaces import append_history
from ..a2_stairs.environment import Environment as PhysicalRollout
from ..a2_stairs.route import M, Phase
from ..go2_supermimic.config.robots import config_for_robot
from ..go2_supermimic.go_supermimic_env_cfg import TGI_BODIES, make_go2_supermimic_env_cfg
from ..go2_supermimic.mdp import a2_perception as lidar
from ..go2_supermimic.mdp.state_spec import CONTEXT_FRICTION, CONTEXT_ORIGIN
from ..go2_supermimic.rl.transition_adapter import _tgi_body_forces
from . import motor
from .course import Curriculum
from .practice import PDStarts, PRACTICE_SHARE
from .scene import Flight, Map, SIZE, StairGeometry, Surface
from .task import BRANCH, PRACTICE, Task


def physical_config(bank, ids, seed, *, noisy, tracker=False):
    """共用场景、接触测量和执行器配置。独立跟踪阶段不构建雷达或想象用传感器。"""
    flights = [Flight(round(rise, 6), round(tread, 6), int(count))
               for rise, tread, count in bank.geometry.tolist()]
    flights_unique = tuple(dict.fromkeys(flights))
    terrain_rows = ids.new_tensor([flights_unique.index(f) for f in flights])
    cfg = config_for_robot("a2")
    cfg.env.num_envs, cfg.env.seed = len(ids), seed
    cfg.env.num_obs_history = 5
    cfg.env.episode_length_s = 600.
    cfg.experiment.actor_phase = cfg.experiment.route_tracking = cfg.experiment.eth_residual = False
    cfg.terrain.tgi = True
    cfg.terrain.patch_size_m = SIZE
    cfg.terrain.core_rows, cfg.terrain.num_cols = len(flights_unique), 1
    cfg.sim.timestep, cfg.control.decimation = motor.DT, motor.SUBSTEPS
    cfg.sim.iterations = 40
    cfg.domain_randomization.enabled = False
    cfg.noise.add_noise = noisy
    cfg.reset.base_offset["pose_range"] = {}
    cfg.reset.joint_offset = {"position_range": (0., 0.), "velocity_range": (0., 0.)}
    terrain = Map(cfg.terrain, flights_unique)
    native = make_go2_supermimic_env_cfg(cfg, terrain_map=terrain)
    native.terminations = {}
    motor.configure(native, cfg)
    if tracker:
        native.scene.sensors = tuple(s for s in native.scene.sensors
                                     if s.name not in ("a2_lidar", "tgi_body_contact"))
    return cfg, native, terrain, flights_unique, terrain_rows


class Environment(PhysicalRollout):
    def __init__(self, n, device, seed, *, bank, training=True, practice=False,
                 courses=(0, 1, 2, 3), levels=(0, 0, 0, 0), period=0, noisy=None):
        if not training and practice:
            raise ValueError("Evaluation requires natural starts")
        self.n = self.num_envs = n
        self.device = torch.device(device)
        self.training, self.practice = training, practice
        self.noisy = training if noisy is None else noisy
        self.samples = {}
        self.pd_starts = None
        self.top_return_frac = 0.
        self.curriculum = Curriculum(n, bank.available, courses=courses, levels=levels, period=period)
        self.ids = torch.arange(n, device=device)
        self.branch = self.curriculum.branch
        self.rows = torch.zeros_like(self.ids)
        self.course = torch.zeros_like(self.ids)
        self.levels = torch.zeros_like(self.ids)
        self.state = None
        self.cfg, native, terrain, self.flights, self.terrain_rows = physical_config(
            bank, self.ids, seed, noisy=self.noisy)
        cfg = self.cfg
        self.raw = raw = ManagerBasedRlEnv(cfg=native, device=device)
        try:
            terrain.bind(raw.scene.terrain.terrain_origins)
            surface = Surface(terrain)
            self.origins = surface.origins
            self.layouts = bank.geometry.clone()
            self.robot = data = raw.scene["robot"].data
            self.task = task = Task(cfg, data.default_joint_pos[0], data.soft_joint_pos_limits[0],
                                    surface, device=device, training=training, bank=bank)
            cfg.env.num_privileged_obs = cfg.env.num_critic_obs = task.spec.privileged_dim
            cfg.env.num_observations, cfg.env.num_obs = 45, 225
            task.bind_env(raw)
            task.tgi_geometry = StairGeometry(task)
            names = raw.scene["tgi_body_contact"].primary_names
            self.order = self.ids.new_tensor([names.index(name) for name in TGI_BODIES])
        except BaseException:
            raw.close()
            raise

    @torch.no_grad()
    def reset(self, ids=None, *, rows=None):
        ids = self.ids if ids is None else ids
        task = self.task
        course, level = self.curriculum.assignment(ids)
        clip = task.bank.select(course, level) if rows is None else rows
        self.rows[ids], self.course[ids], self.levels[ids] = clip, course, level
        terrain = self.terrain_rows[clip]
        origins = self.origins[terrain]
        layout = task.surface.layouts[terrain]
        self.raw.scene.terrain.env_origins[ids] = origins
        sim, robot = self.raw.sim, self.raw.scene["robot"]
        # MjLab 的局部 reset 也会向全部电机写一次控制量，导致其他行多推进一个子步。
        partial = len(ids) < self.n
        if partial:
            ctrl, queue = sim.data.ctrl.clone(), motor.read_motors(robot)
        self.raw.reset(env_ids=ids)
        if partial:
            sim.data.ctrl.copy_(ctrl)
            motor.restore_motors(robot, queue)
        # 第一帧是专家执行前自然起点。局部坐标以首棱为零，不能沿用旧任务的居中地形平移。
        q = task.bank.qpos[clip, 0].clone()
        q[:, :3] += origins
        robot.reset(ids)
        sim.data.ctrl[ids] = 0.
        sim.data.qacc_warmstart[ids] = 0.
        sim.data.qpos[ids] = q
        sim.data.qvel[ids] = task.bank.qvel[clip, 0]
        sim.forward()
        sim.sense()
        physical = task.read_physical(self.raw)[ids]
        context = physical.new_zeros(len(ids), task.spec.context_dim)
        context[:, CONTEXT_FRICTION] = .6
        context[:, CONTEXT_ORIGIN] = origins
        context[:, CONTEXT_ORIGIN.start] += (layout[:, 0]-1).relu()*layout[:, 2]/2
        current = task.start(physical, context, layout, self.branch[ids], course, level, clip)
        task.capture_lidar(self.raw, current, ids)
        history = task.observe(current, noisy=self.noisy)[:, None].repeat(1, task.spec.history_length, 1)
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
        task, scene = self.task, self.raw.scene
        self.raw.step(action)
        final = task.advance(self.state, action, task.read_physical(self.raw),
                             applied_motor=motor.read_motors(scene["robot"]))
        feet = scene["feet_ground_contact"].data.force_history
        load = -feet[..., 2]
        lateral = feet[..., :2].norm(dim=-1)
        bearing = (load >= lidar.MIN_SUPPORT_N) & (load > lidar.MAX_SIDE_FRICTION*lateral)
        final.memory[:, task.support_peak] = torch.where(bearing, load, 0.).amax(-1)
        final.memory[:, task.side_peak] = torch.where(bearing, 0., lateral).amax(-1)
        forces = _tgi_body_forces(feet, scene["tgi_body_contact"].data.force_history, self.order)
        final.context[:, -39:] = forces.flatten(1)
        task.capture_lidar(self.raw, final, slice(None))
        terms = task.reward_terms(self.state, action, final)
        done = task.terminal(final)
        route = task.route(final)
        if self.practice:
            previous = task.route(self.state)
        self.history = append_history(self.history, task.observe(final, noisy=self.noisy))
        self.state = final.detached_clone()
        if self.practice:
            self.remember(previous, route, done)
        ids = done.nonzero().flatten()
        if len(ids):
            self.curriculum.record(ids, self.course[ids], self.levels[ids],
                                   final.memory[ids, PRACTICE] == 0, route[ids, M.PHASE] == Phase.SUCCESS)
            self.reset(ids)
            if self.practice and (self.samples or self.pd_starts is not None):
                self.revisit(ids)
        return final, terms, done

    def attach_pd_windows(self, data):
        if not self.training or not self.practice:
            raise ValueError("PD starts require training with practice enabled")
        self.pd_starts = PDStarts(self, data)

    @torch.no_grad()
    def revisit(self, ids):
        """每个重置行只抽一次，未匹配的练习保留自然起步。"""
        clip = self.rows[ids]
        draw = torch.rand(len(ids), device=self.device)
        fields = self.practice_fields()
        restored = False
        use_pd = torch.zeros_like(draw, dtype=torch.bool)
        if self.pd_starts is not None:
            use_pd, source = self.pd_starts.select(clip, draw)
            selected = ids[use_pd]
            if len(selected):
                restored = True
                for key, tensor in self.pd_starts.fields.items():
                    fields[key][selected] = tensor[source].to(self.device)
                fields["elapsed"][selected] = self.task.route(self.state)[selected, M.CLOCK].long()
                self.state.memory[selected, BRANCH] = self.branch[selected].float()
                self.state.memory[selected, PRACTICE] = 2.
        if self.samples:
            own = (self.samples["row"][ids] == clip) & ~use_pd & (draw < PRACTICE_SHARE)
            selected = ids[own]
            if len(selected):
                restored = True
                for key, tensor in fields.items():
                    tensor[selected] = self.samples[key][selected]
                self.state.memory[selected, PRACTICE] = 1.
        motor.restore_motors(self.raw.scene["robot"], self.state.memory[:, self.task.motor_slot])
        if restored:
            self.raw.sim.forward()
            self.raw.sim.sense()

    def promote(self):
        return self.curriculum.promote()

    def snapshot(self):
        return dict(super().snapshot(), curriculum=self.curriculum.snapshot(), noisy=self.noisy)

    def resume(self, snapshot):
        if self.noisy != snapshot["noisy"]:
            raise ValueError("Observation noise setting changed")
        self.curriculum.resume(snapshot["curriculum"])
        super().resume(snapshot)
        self.course.copy_(self.task.course(self.state))
        self.levels.copy_(self.task.level(self.state))
        motor.restore_motors(self.raw.scene["robot"], self.state.memory[:, self.task.motor_slot])
