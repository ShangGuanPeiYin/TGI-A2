# Copyright (c) 2026-2027 zh
"""运动跟踪器自然起步的独立物理闭环。参考仅参与动作生成，不代替任务判据。"""

import torch
from mjlab.envs import ManagerBasedRlEnv

from ..a2_stairs.route import Failure, M, Phase, _foot_positions, advance, contacts, initial
from ..go2_supermimic.mdp.reference_rotations import quat_to_mat
from ..go2_supermimic.mdp.reference_state import FOOT_CONTACT_FORCE
from ..go2_supermimic.mdp.reference_task import Go2ReferenceTaskModel
from . import motor
from .course import DOWN, FLAT, LEVELS, PLATE_WIDTH, ROUND, UP
from .environment import physical_config
from .scene import StairGeometry, Surface
from .tracker_sim import Stability, collect, initial_offsets, next_frame, top_contact


class Footfalls:
    """离地后有方向地重新承重，按前后腿分别统计左右交替，排除抖动或平移拖行。"""

    def __init__(self, x):
        self.anchor = x.clone()
        self.seen = torch.zeros_like(x, dtype=torch.bool)
        self.air = torch.zeros_like(x, dtype=torch.long)
        self.count = torch.zeros_like(self.air)
        self.pending = torch.zeros_like(self.seen)
        self.touch = x.clone()
        self.landed = torch.zeros_like(self.seen)
        self.last = self.air[:, :2].clone()
        self.swaps = torch.zeros_like(self.last)
        self.held = torch.zeros_like(self.last)

    def clear(self, done):
        self.seen &= ~done[:, None]
        self.air.masked_fill_(done[:, None], 0)
        self.pending &= ~done[:, None]
        self.last.masked_fill_(done[:, None], 0)
        self.held.masked_fill_(done[:, None], 0)

    @staticmethod
    def _side(landing):
        pair = landing.long().reshape(-1, 2, 2)
        return pair[:, :, 0]-pair[:, :, 1]

    def _record(self, side):
        self.swaps += self.last*side < 0
        self.last = torch.where(side != 0, side, self.last)

    def update(self, x, loaded, free, enabled, direction, *, light=None):
        valid = enabled[:, None]
        # 首触坐标仅能留到下一拍，不能用拖行后的承重坐标凑够步长。
        ready = valid & self.seen & (self.air >= 2)
        first = torch.where(self.pending, self.touch, x)
        landing = valid & loaded & (ready | self.pending) & ((first-self.anchor)*direction >= .03)
        self.count += landing
        if light is None:
            light = ~(free | loaded)
        waiting = ready & light
        self.touch = torch.where(waiting, x, self.touch)
        # 卸载时的轻触仍属于原支撑；已有离地或待确认事件则不能当作卸载。
        unloading = light & (self.air == 0) & ~self.pending & self.seen
        self.seen = valid & (loaded | waiting | unloading | (free & self.seen & ~self.pending))
        # 先结算上一拍首次触地的一对脚。若一脚直接承重而另一脚轻触，合并为同一拍。
        self._record((self.held + self._side(landing & self.pending))*valid)
        direct = self._side(landing & ready)
        defer = waiting.reshape(-1, 2, 2).any(2)
        self.held = torch.where(defer, direct, 0)
        self._record(torch.where(defer, 0, direct))
        self.pending = waiting
        self.air = torch.where(valid & free & self.seen, self.air+1, 0)
        self.landed |= landing
        self.anchor = torch.where(valid & loaded, x, self.anchor)
        self.clear(~enabled)

    def passed(self):
        return self.landed.all(1) & (self.swaps >= 1).all(1)


class RouteCheck:
    """基于实测足端与机身状态独立记账。终止行冻结，禁止失败后原地重开。"""

    def __init__(self, course, layout, origin, start, distances, lengths):
        self.course = course
        self.origin = origin.clone()
        self.origin[:, 0] += (layout[:, 0]-1).clamp_min(0)*layout[:, 2]/2
        self.start = start[:, 70].clone()
        self.turn = self.start.clone()
        self.pos = self.start.clone()
        self.active = torch.ones_like(self.start, dtype=torch.bool)
        self.stopped = ~self.active
        self.peak_yaw = torch.zeros_like(self.start)
        self.distances = distances
        self.lengths = lengths
        self.ascended = start.new_zeros(len(start), 4)
        self.descended = torch.zeros_like(self.ascended)
        self.peak_leg = torch.zeros_like(self.start)
        self.peak_pitch = torch.zeros_like(self.start)
        self.low_support = torch.zeros_like(self.start)
        self.route = initial(layout, start.new_tensor([.25, .22]).expand(len(start), 2), .02,
                             top_return=torch.full_like(self.active, course == DOWN))
        self.route[:, M.ORIGIN] = self.start-self.origin[:, 0]
        if course == FLAT:
            self.route[:, M.PHASE] = Phase.PLATFORM
        x = _foot_positions(start, origin)[1][:, :, 0]
        self.forward, self.backward = Footfalls(x), Footfalls(x)

    def update(self, p, clearance):
        previous = self.route
        route = advance(previous, p, self.origin, .02, clearance, half_width=PLATE_WIDTH/2,
                        foot_margin=.032, platform_distance=self.distances[0],
                        exit_distance=self.distances[1], stop_at_exit=True)
        turn = (previous[:, M.PHASE] == Phase.STOP) & (route[:, M.PHASE] == Phase.RETURN)
        if self.course in (FLAT, UP):
            route[turn, M.PHASE] = Phase.EXIT if self.course == FLAT else Phase.SUCCESS
        # 守住最终停稳直到参考末端，不能先报成功而截去剩余动作。各行单独超时。
        early = (route[:, M.PHASE] == Phase.SUCCESS) & (route[:, M.CLOCK] < self.lengths)
        route[:, M.PHASE] = torch.where(early, previous[:, M.PHASE], route[:, M.PHASE])
        route[:, M.ORIGIN] = torch.where(early, previous[:, M.ORIGIN], route[:, M.ORIGIN])
        turn &= ~early
        expired = (route[:, M.CLOCK] >= self.lengths+50) & (route[:, M.PHASE] != Phase.SUCCESS)
        route[:, M.FAIL].masked_fill_(expired & (route[:, M.FAIL] == 0), Failure.TIME)
        self.route = torch.where(self.active[:, None], route, previous)
        self.pos = torch.where(self.active, p[:, 70], self.pos)
        self.peak_yaw = torch.where(self.active, torch.maximum(self.peak_yaw, p[:, 72].abs()), self.peak_yaw)
        self.turn = torch.where(self.active & turn, self.pos, self.turn)
        self.stopped |= self.active & turn
        _, x, level, loaded, gap = contacts(p, self.origin, self.route, PLATE_WIDTH/2)
        free = (p[:, 93:97] < .5) & (gap > 0)
        light = top_contact(p, gap) & ~loaded
        returning = previous[:, M.PHASE] >= Phase.RETURN
        self.peak_leg = torch.where(self.active, torch.maximum(self.peak_leg, p[:, 121]), self.peak_leg)
        self.peak_pitch = torch.where(self.active, torch.maximum(self.peak_pitch, p[:, 1].abs()), self.peak_pitch)
        self.low_support += self.active & (loaded.sum(1) < 2)
        if self.course != FLAT:
            # 每只足独立记下一层，防止单足越级或仅某条腿踏中就算四足完成。
            count = self.route[:, M.COUNT, None]
            ascending = self.active & ~returning
            self.ascended += ascending[:, None] & loaded & (level == self.ascended+1)
            if self.course in (DOWN, ROUND):
                # 同一层必须由后足先建立承重。按 FL/FR/RL/RR 足序检查前足首次进入。
                depth = count-level
                hit = (self.active & returning)[:, None] & loaded & (depth == self.descended+1)
                premature = hit[:, :2] & (depth[:, :2] > self.descended[:, 2:].amax(1, keepdim=True))
                route[:, M.FAIL].masked_fill_(premature.any(1) & (route[:, M.FAIL] == 0), Failure.SKIP)
                self.route[:, M.FAIL] = torch.where(self.active, route[:, M.FAIL], self.route[:, M.FAIL])
                self.descended += hit
        self.forward.update(x, loaded, free, self.active & ~returning, 1, light=light)
        self.backward.update(x, loaded, free, self.active & returning, -1, light=light)
        self.active &= (route[:, M.FAIL] == 0) & (route[:, M.PHASE] != Phase.SUCCESS)
        self.forward.clear(turn | ~self.active)
        self.backward.clear(~self.active)
        return loaded

    def report(self, stability=None):
        route = self.route
        finished = (route[:, M.PHASE] == Phase.SUCCESS) & (route[:, M.FAIL] == 0)
        gait = self.forward.passed() if self.course != DOWN else torch.ones_like(finished)
        if self.course != UP:
            gait &= self.backward.passed()
        stairs = torch.ones_like(finished)
        if self.course in (UP, ROUND):
            stairs &= self.ascended.amin(1) == route[:, M.COUNT]
        if self.course in (DOWN, ROUND):
            stairs &= self.descended.amin(1) == route[:, M.COUNT]
        failures = {f.name: int((route[:, M.FAIL] == f).sum()) for f in Failure if f != Failure.NONE}
        failures.update(INCOMPLETE=int(self.active.sum()), GAIT=int((finished & ~gait).sum()),
                        FOOT_SEQUENCE=int((finished & gait & ~stairs).sum()))
        peak = torch.where(self.stopped | (self.course == DOWN), self.turn, self.pos)
        passed = finished & gait & stairs
        stats = stability.report(passed) if stability is not None else {}
        return dict(success=int(passed.sum()), total=len(route), failures=failures, **stats,
                    forward_m=float((peak-self.start).mean()), backward_m=float((peak-self.pos).mean()),
                    forward_swaps=float(self.forward.swaps.sum(1).float().mean()),
                    backward_swaps=float(self.backward.swaps.sum(1).float().mean()),
                    stop=int(self.stopped.sum()), final_stop=int(finished.sum()),
                    max_yaw_rad=float(self.peak_yaw.max()), peak_leg_n=float(self.peak_leg.max()),
                    peak_pitch_rad=float(self.peak_pitch.max().clamp_max(1.).asin()),
                    low_support_steps=int(self.low_support.sum()), up=float(self.ascended.amin(1).mean()),
                    down=float(self.descended.amin(1).mean()), active_steps=int(route[:, M.CLOCK].sum()))


class TrackerSimulator:
    """共享物理场景，独占所有槽位。无雷达、专家接管、旧分支采样、奖励和世界模型。"""

    def __init__(self, bank, *, device, seed, num_envs):
        if not 1 <= num_envs <= 4096:
            raise ValueError("Expected 1 to 4096 physical slots")
        self.bank, self.seed = bank, seed
        self.ids = torch.arange(num_envs, device=device)
        cfg, native, terrain, _, self.rows = physical_config(bank, self.ids, seed, noisy=False, tracker=True)
        self.raw = raw = ManagerBasedRlEnv(cfg=native, device=device)
        try:
            terrain.bind(raw.scene.terrain.terrain_origins)
            self.surface = Surface(terrain)
            data = raw.scene["robot"].data
            self.measure = Go2ReferenceTaskModel(cfg, data.default_joint_pos[0], data.soft_joint_pos_limits[0],
                                                self.surface, device=device)
            self.measure.bind_env(raw)
            self.geometry = StairGeometry(self.measure)
        except BaseException:
            raw.close()
            raise

    def collect(self, policy, *, data, clip_id, start_tick, max_steps=None, observer, seed=None):
        return collect(self, policy, data=data, clip_id=clip_id, start_tick=start_tick,
                       max_steps=max_steps, observer=observer, seed=seed)

    def close(self):
        self.raw.close()

    def _reset(self, clip, seed):
        raw, sim = self.raw, self.raw.sim
        origin = self.surface.origins[self.rows[clip]]
        raw.scene.terrain.env_origins[:] = origin
        raw.reset()
        raw.scene["robot"].reset(self.ids)
        sim.data.ctrl.zero_()
        sim.data.qacc_warmstart.zero_()
        sim.data.qpos[:] = self.bank.qpos[clip, 0]
        sim.data.qpos[:, :3] += origin
        sim.data.qpos[:, :2] += initial_offsets(self.ids, seed)
        sim.data.qvel[:] = self.bank.qvel[clip, 0]
        sim.forward()
        sim.sense()
        return origin

    def _distances(self, clip, course):
        if course != FLAT:
            return (.20 if course == UP else 3., 3.)
        # 每段停车窗口从参考里程前 10 cm 开始，沿用 25 cm 窗宽和最低行程。
        bank = self.bank
        turn = bank.qpos[:, :, 0].amax(1)[clip]
        return ((turn-bank.qpos[clip, 0, 0]-.10).clamp_min(1.),
                (turn-bank.qpos[clip, bank.lengths[clip]-1, 0]-.10).clamp_min(1.1))

    @torch.no_grad()
    def evaluate(self, policy, course, level, *, clip_id=None, max_steps=None, observer=None, seed=None):
        from .tracker_data import proprio

        bank, ids = self.bank, self.ids
        if course not in range(4) or level not in range(len(LEVELS)) or (max_steps is not None and max_steps < 1):
            raise ValueError("Invalid course, level or step limit")
        if clip_id is None:
            clip = bank.select(torch.full_like(ids, course), torch.full_like(ids, level))
        else:
            clip = torch.as_tensor(clip_id, device=ids.device, dtype=torch.long).expand_as(ids)
        if ((clip < 0) | (clip >= len(bank.lengths))).any():
            raise ValueError("Invalid clip index")
        valid = (bank.course[clip] == course) & (bank.level[clip] == level)
        if not valid.all():
            raise ValueError("Clip does not match course and level")
        seed = self.seed if seed is None else seed
        origin = self._reset(clip, seed)
        raw, sim = self.raw, self.raw.sim
        p = self.measure.read_physical(raw)
        gate = RouteCheck(course, self.surface.layouts[self.rows[clip]], origin, p, self._distances(clip, course),
                          bank.lengths[clip])
        loaded = contacts(p, gate.origin, gate.route, PLATE_WIDTH/2)[3]
        tick = torch.zeros_like(ids)
        q = sim.data.qpos.clone()
        q[:, :3] -= origin
        distinct = len(q.unique(dim=0))
        history = proprio(q, sim.data.qvel, q.new_zeros(len(q), 12))[:, None].repeat(1, 10, 1)
        limit = int(bank.lengths[clip].max())+50
        if max_steps is not None:
            limit = min(limit, max_steps)
        stability = Stability(ids)
        error = q.new_zeros(2)
        for i in range(limit):
            reference = bank.reference(clip, tick, q[:, :3], q[:, 3:7])
            delta = q-bank.qpos[clip, tick]
            norms = torch.stack((delta[:, :3].norm(dim=1), delta[:, 7:].abs().mean(1)), 1)
            error += torch.where(gate.active[:, None], norms, 0.).sum(0)
            action = policy(history, reference)
            if action.shape != (len(ids), 12) or not torch.isfinite(action).all():
                raise ValueError("Expected finite [N,12] policy actions")
            if observer is not None:
                # 发令前瞬时承重，仅供复标。沿用路线的侧碰/踏面过滤，阈值与 MPC 标签一致。
                support = loaded & (-p[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)[:, :, 2] >= 6.)
                observer(dict(loaded=support, qpos=q, qvel=sim.data.qvel.clone(), motor=motor.read_motors(raw.scene["robot"]),
                              clip=clip, tick=tick, history=history, reference=reference, action=action,
                              active=gate.active.clone(), elapsed=i, geometry=bank.geometry[clip]))
            raw.step(action)
            q = sim.data.qpos.clone()
            clearance = self.geometry.base_clearance((q[:, :3], quat_to_mat(q[:, 3:7])))
            q[:, :3] -= origin
            p = self.measure.read_physical(raw)
            previous = gate.active.clone()
            loaded = gate.update(p, clearance)
            tick = next_frame(bank, clip, tick, torch.full_like(tick, i+1), course, q[:, :3],
                              _foot_positions(p, origin)[1], loaded)
            stability.update(p, loaded, previous, bank.qpos[clip, tick, 3:7], bank.qvel[clip, tick, 3:6])
            if not gate.active.any():
                break
            history = torch.cat((history[:, 1:], proprio(q, sim.data.qvel, action)[:, None]), dim=1)
        result = gate.report(stability)
        xyz, joints = (error/result["active_steps"]).tolist()
        return dict(result, reference_error_m=xyz, joint_mae_rad=joints, steps=i+1, seed=seed, course=course, level=level,
                    clips=int(clip.unique().numel()), jitter_xy_m=.01, distinct_initial_conditions=distinct)


def evaluate_tracker(policy, bank, *, device, seed, num_envs, course, level, **kwargs):
    sim = TrackerSimulator(bank, device=device, seed=seed, num_envs=num_envs)
    try:
        return sim.evaluate(policy, course, level, **kwargs)
    finally:
        sim.close()
