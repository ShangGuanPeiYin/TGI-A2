# Copyright (c) 2026-2027 zh
"""感知与运动策略共用的命令、状态、路线和任务反馈。"""

from dataclasses import replace

import torch

from agents.supermimic.interfaces import TaskState
from ..a2_stairs.environment import Task as RouteTask
from ..a2_stairs.route import Failure, M, Phase, _foot_positions, advance, contacts, initial, rewards
from ..go2_supermimic.mdp import a2_perception as lidar
from ..go2_supermimic.mdp.reference_state import JOINT_TORQUE
from ..go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN, ELAPSED_TIME, PREVIOUS_ACTION
from . import motor
from .course import DOWN, FLAT, PLATE_WIDTH, UP
from .perception import RollingMap

# 前 13 项是 TGI 的上次动作、回合时钟；末 24 项沿用路线与足端承重锁存。
BRANCH, COURSE, LEVEL, CLIP, FRAME, PRACTICE = range(13, 19)


class Task(RollingMap, RouteTask):
    motor_slot = slice(19, 55)
    support_peak = slice(55, 59)
    side_peak = slice(59, 63)
    body_friction = .6

    def __init__(self, *args, bank, **kwargs):
        super().__init__(*args, **kwargs)
        self.bank = bank
        self.foothold_predictor = torch.nn.Identity()
        self.observation_term_dims = (3, 3, 12, 12, 12, 3)
        start = self.setup_lidar(self.side_peak.stop)
        self.spec = replace(self.spec, observation_dim=45, privileged_dim=250+33+1+36,
                            semantic_id="a2_visual_lidar", model_id="a2_visual_motor",
                            memory_dim=start+len(M)+4)
        self.cfg.env.num_obs = 45*self.spec.history_length
        self.cfg.env.num_observations = 45
        self.cfg.env.num_privileged_obs = self.cfg.env.num_critic_obs = self.spec.privileged_dim

    @staticmethod
    def branch(state):
        return state.memory[:, BRANCH].long()

    @staticmethod
    def course(state):
        return state.memory[:, COURSE].long()

    @staticmethod
    def level(state):
        return state.memory[:, LEVEL].long()

    @staticmethod
    def indices(state):
        return state.memory[:, CLIP].long(), state.memory[:, FRAME].long()

    def _origin(self, state):
        # 旧路线状态机用首末棱中点为原点，专家和场景以首棱为原点。
        origin = state.context[:, CONTEXT_ORIGIN].clone()
        origin[:, 0] -= self.route(state)[:, M.EDGE]
        return origin

    def local_xyz(self, state):
        return self.world_position(state)-self._origin(state)

    def local_feet(self, state):
        return _foot_positions(state.physical, self._origin(state))[1]

    def loaded(self, state):
        return contacts(state.physical, state.context[:, CONTEXT_ORIGIN], self.route(state), PLATE_WIDTH/2)[3]

    def reference(self, state):
        return self.bank.reference(*self.indices(state), self.local_xyz(state), state.physical[:, self.root_quat])

    def privileged(self, state):
        return torch.cat((super().privileged(state), self.reference(state)[:, 0],
                          state.memory[:, BRANCH:BRANCH+1], state.memory[:, self.motor_slot]), -1)

    def observe(self, state, *, noisy=False):
        obs = self.actor_proprioception(state)
        if noisy and self.cfg.noise.add_noise:
            obs = obs + (torch.rand_like(obs)*2-1)*self.noise_amplitude
        return obs

    def start(self, physical, context, layout, branch, course, level, clip):
        memory = physical.new_zeros((len(physical), self.spec.memory_dim))
        memory[:, self.map_memory.stop-1] = -1.
        memory[:, self.cache] = -1.
        memory[:, BRANCH:FRAME] = torch.stack((branch, course, level, clip), 1)
        memory[:, -4:] = lidar.supporting_feet(physical)
        speeds = physical.new_tensor([.25, .22]).expand(len(physical), 2)
        m = initial(layout, speeds, self.dt, top_return=course == DOWN)
        m[:, M.ORIGIN] = physical[:, 70]-context[:, CONTEXT_ORIGIN.start]
        m[:, M.PHASE] = torch.where(course == FLAT, Phase.PLATFORM, m[:, M.PHASE])
        memory[:, -4-len(M):-4] = m
        cmd = self._commands(m, physical[:, 70]-context[:, CONTEXT_ORIGIN.start], course)
        return TaskState(physical, memory, cmd, context)

    @staticmethod
    def _distances(course):
        platform = torch.where(course == FLAT, 1., torch.where(course == UP, .20, 3.))
        exit_distance = torch.where(course == FLAT, 1.1, 3.)
        return platform, exit_distance

    def _commands(self, m, x, course):
        phase = m[:, M.PHASE]
        forward, back = self._distances(course)
        dx = x-m[:, M.ORIGIN]
        target = torch.where(phase >= Phase.RETURN, -m[:, M.REVERSE], m[:, M.FORWARD])
        target = torch.where(phase == Phase.PLATFORM, ((forward-dx)*.6).clamp(.12, .25), target)
        target = torch.where(phase == Phase.STOP,
                             torch.where(dx < forward, .12, torch.where(dx > forward+.25, -.12, 0.)), target)
        target = torch.where(phase == Phase.EXIT, torch.where(-dx >= back, torch.where(-dx > back+.25, .12, 0.), -((back+dx)*.6).clamp(.12, .22)), target)
        target = torch.where(phase == Phase.SUCCESS, 0., target)
        zero = torch.zeros_like(target)
        return torch.stack((target, zero, zero), -1)

    @torch.no_grad()
    def _route_step(self, state, nxt):
        prior = self.route(state)
        origin = state.context[:, CONTEXT_ORIGIN]
        course = self.course(state)
        platform, back = self._distances(course)
        clearance = self.tgi_geometry.base_clearance(self.generalized_state(nxt))
        m = advance(prior, nxt.physical, origin, self.dt, clearance,
                    half_width=PLATE_WIDTH/2, foot_margin=.032, platform_distance=platform,
                    exit_distance=back, stop_at_exit=True)
        reverse = (prior[:, M.PHASE] == Phase.STOP) & (m[:, M.PHASE] == Phase.RETURN)
        m[:, M.PHASE] = torch.where(reverse & (course == UP), Phase.SUCCESS, m[:, M.PHASE])
        m[:, M.PHASE] = torch.where(reverse & (course == FLAT) & (self.level(state) == 0), Phase.SUCCESS, m[:, M.PHASE])
        m[:, M.PHASE] = torch.where(reverse & (course == FLAT) & (self.level(state) > 0), Phase.EXIT, m[:, M.PHASE])
        self.route(nxt).copy_(m)
        nxt.command.copy_(self._commands(m, nxt.physical[:, 70]-origin[:, 0], course))
        nxt.memory[:, FRAME] = self.bank.match(*self.indices(state), self.local_xyz(nxt),
                                                self.local_feet(nxt), self.loaded(nxt), nxt.command)

    def motor_step(self, memory, action, previous, current):
        target = self.default_joint_pos+self.tgi_geometry.scale*action
        return motor.predict(memory, target, self.tgi_geometry, previous, current)

    def advance(self, state, action, next_physical, *, applied_motor=None):
        memory = state.memory.clone()
        memory[:, PREVIOUS_ACTION] = action
        memory[:, ELAPSED_TIME] = (self.route(state)[:, M.CLOCK]+1)*self.dt
        memory[:, -4:] = lidar.support_latch(next_physical, self.support_latch(state))
        memory[:, self.support_peak] = 0.
        memory[:, self.side_peak] = 0.
        self.deliver(memory)
        if applied_motor is None:
            prior = self.generalized_state(state)
            applied_motor = self.motor_step(state.memory[:, self.motor_slot], action, prior,
                (next_physical[:, 10:22]+self.default_joint_pos, next_physical[:, 22:34]))
            next_physical = next_physical.clone()
            next_physical[:, JOINT_TORQUE] = applied_motor[:, -12:]
        memory[:, self.motor_slot] = applied_motor
        nxt = TaskState(next_physical, memory, state.command, state.context)
        self._route_step(state, nxt)
        return nxt

    def reward_terms(self, before, action, final, failure_probability=None):
        from .policy import tracking_terms

        terms = rewards(self, before, action, final, failure_probability=failure_probability,
                        half_width=PLATE_WIDTH/2, parking=before.command[:, 0].abs() < .001)
        terms.update(tracking_terms(self, final))
        return terms

    def terminal(self, state):
        m = self.route(state)
        return (m[:, M.PHASE] == Phase.SUCCESS) | (m[:, M.FAIL] != Failure.NONE)
