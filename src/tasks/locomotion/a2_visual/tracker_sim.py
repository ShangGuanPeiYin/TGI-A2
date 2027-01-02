# Copyright (c) 2026-2027 zh
"""运动跟踪器的训练段落物理恢复和自然闭环稳定性统计。"""

import torch

from ..a2_stairs.route import Failure, M, _foot_positions, advance, contacts, initial
from ..go2_supermimic.mdp.a2_perception import MAX_SIDE_FRICTION
from ..go2_supermimic.mdp.reference_state import FOOT_CONTACT_FORCE
from ..go2_supermimic.mdp.reference_rotations import quat_to_mat
from . import motor
from .course import FLAT, PLATE_WIDTH
from .tracker_data import HISTORY, proprio


def initial_offsets(ids, seed):
    """首行名义起点，其余行在 ±1 cm 内分层扰动。相同几何也不重复计算名义轨迹。"""
    rng = torch.Generator(device=ids.device).manual_seed(seed)
    xy = torch.rand((len(ids), 2), device=ids.device, generator=rng)
    xy[:, 0] = (ids + xy[:, 0]) / len(ids)
    xy[0] = .5
    return (xy-.5)*.02


def next_frame(bank, clip, tick, elapsed, course, xyz, feet, loaded):
    """平地严格按物理时钟，梯段最多早晚五拍。不跨换足事件追帧。"""
    end = bank.lengths[clip]-1
    if course == FLAT:
        return torch.minimum(elapsed, end)
    command = bank.command[clip, torch.minimum(tick+1, end)]
    match = bank.match(clip, tick, xyz, feet, loaded, command)
    # 物理时钟每次只前进一拍，所以下界不会迫使参考跳过换足。
    return torch.minimum(torch.maximum(match, elapsed-5), torch.minimum(elapsed+5, end))


def top_contact(p, gap):
    force = p[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)
    normal = -force[..., 2]
    return ((p[:, 93:97] >= .5) & (gap.abs() <= .03)
            & (normal > MAX_SIDE_FRICTION * force[..., :2].norm(dim=-1)))


class Stability:
    """比较实测姿态与同一相位的专家，避免用平地倾角上限误杀陡梯。"""

    def __init__(self, ids):
        self.peak = torch.zeros((len(ids), 4), device=ids.device)
        self.flight = torch.zeros_like(ids)
        self.longest = torch.zeros_like(ids)
        self.unsupported = torch.zeros_like(ids)
        self.speed = self.peak.new_zeros(2)

    def update(self, p, loaded, active, quat, omega):
        rotation = 2*(p[:, 125:129]*quat).sum(1).abs().clamp_max(1.).acos().rad2deg()
        rate = (p[:, 7:10]-omega).norm(dim=1)
        values = torch.stack(((-p[:, 3]).clamp(-1, 1).acos().rad2deg(),
                              p[:, 7:10].norm(dim=1), rotation, rate), 1)
        self.peak = torch.where(active[:, None], torch.maximum(self.peak, values), self.peak)
        airborne = ~loaded.any(1) & active
        self.flight = torch.where(airborne, self.flight+1, 0)
        self.longest = torch.maximum(self.longest, self.flight)
        self.unsupported += airborne
        # 足心速度含球足滚动，不将它直接作为足底滑移门槛。
        supported = active[:, None] & loaded
        speed = p[:, 85:93].reshape(-1, 4, 2).norm(dim=2)
        self.speed += torch.stack((torch.where(supported, speed, 0.).sum(), supported.sum()))

    def report(self, passed):
        ok = (self.peak[:, 2] <= 10.) & (self.peak[:, 3] <= 1.) & (self.longest <= 2)
        tilt, omega, angle, rate = self.peak.mean(0).tolist()
        return dict(stable=int((passed & ok).sum()), peak_tilt_deg=tilt, peak_omega=omega,
                    peak_rotation_error_deg=angle, peak_rate_error=rate,
                    unsupported_steps=int(self.unsupported.sum()), longest_unsupported=int(self.longest.max()),
                    slip_speed=float(self.speed[0]/self.speed[1].clamp_min(1.)))


def restore(raw, ids, origin, snapshot, offset):
    """位置偏移只发生在轨迹开始之前，延迟和末输出保持原控制顺序。"""
    sim, robot = raw.sim, raw.scene["robot"]
    raw.scene.terrain.env_origins[:] = origin
    raw.reset()
    robot.reset(ids)
    sim.data.qpos[:] = snapshot["qpos"]
    sim.data.qpos[:, :3] += origin
    sim.data.qpos[:, :2] += offset
    sim.data.qvel[:] = snapshot["qvel"]
    sim.data.time[:] = snapshot["time"]
    sim.data.qacc_warmstart[:] = snapshot["warmstart"]
    motor.restore_motors(robot, snapshot["motor"])
    for actuator in robot.actuators:
        sim.data.ctrl[:, actuator.global_ctrl_ids] = snapshot["ctrl"][:, actuator.target_ids]
    sim.forward()
    sim.sense()
    # 前向求解可能写回热启动量；第一物理步要从原状态开始。
    sim.data.qacc_warmstart[:] = snapshot["warmstart"]


@torch.no_grad()
def collect(simulator, policy, *, data, clip_id, start_tick, max_steps=None, observer, seed=None):
    """只供训练。每行独立选取任务和片段。预滚消耗真实策略步，不提交重标候选。"""
    ids, bank, raw = simulator.ids, simulator.bank, simulator.raw
    clip = torch.as_tensor(clip_id, device=ids.device, dtype=torch.long)
    start = torch.as_tensor(start_tick, device=ids.device, dtype=torch.long)
    if (data.bank is not bank or clip.shape != ids.shape or start.shape != ids.shape
            or (max_steps is not None and max_steps < 1)):
        raise ValueError("Invalid tracker collection request")
    if ((clip < 0) | (clip >= len(bank.lengths))).any() or (data.split[data.starts[clip]] != 0).any():
        raise ValueError("Collection requires training routes")
    lengths = bank.lengths[clip]
    if ((start < 0) | (start >= lengths)).any():
        raise ValueError("Invalid tracker collection start")
    first = (start-HISTORY).clamp_min(0)
    snap = data.snapshot(clip, first)
    offset = initial_offsets(ids, simulator.seed if seed is None else seed)
    origin = simulator.surface.origins[simulator.rows[clip]]
    restore(raw, ids, origin, snap, offset)
    layout = simulator.surface.layouts[simulator.rows[clip]]
    route = initial(layout, layout.new_tensor([.25, .22]).expand(len(ids), 2), .02)
    center = origin.clone()
    center[:, 0] += route[:, M.EDGE]
    state = raw.sim.data
    anchor = snap["anchor"].clone()
    anchor[:, :, :2] += offset[:, None]
    history, tick = snap["history"], first
    active = torch.ones_like(ids, dtype=torch.bool)
    steps, failure = torch.zeros_like(ids), torch.zeros_like(ids)
    p = simulator.measure.read_physical(raw)
    remaining = lengths-first
    if max_steps is not None:
        remaining = torch.minimum(remaining, start-first+max_steps)
    for i in range(int(remaining.max())):
        q = state.qpos.clone()
        q[:, :3] -= origin
        feet = _foot_positions(p, origin)[1]
        _, _, level, loaded, gap = contacts(p, center, route, PLATE_WIDTH/2)
        contact = top_contact(p, gap)
        support = loaded & (-p[:, 99:109:3] >= 6.)
        anchor = torch.where(support[:, :, None], feet, anchor)
        reference = bank.reference(clip, tick, q[:, :3], q[:, 3:7])
        action = policy(history, reference)
        if action.shape != (len(ids), 12) or not (torch.isfinite(action).all(1) | ~active).all():
            raise ValueError("Expected finite [N,12] policy actions")
        eligible = active & (first+i >= start)
        observer(dict(active=eligible, elapsed=i, clip=clip, tick=tick, history=history,
                      geometry=bank.geometry[clip], qpos=q, qvel=state.qvel.clone(),
                      warmstart=state.qacc_warmstart.clone(), motor=motor.read_motors(raw.scene["robot"]),
                      loaded=support, contact=contact, feet=feet, anchor=anchor, tread=level,
                      reference=reference, action=action))
        raw.step(torch.where(active[:, None], action, 0.))
        steps += active
        p = simulator.measure.read_physical(raw)
        q = state.qpos.clone()
        clearance = simulator.geometry.base_clearance((q[:, :3], quat_to_mat(q[:, 3:7])))
        # 片段可能从任意踏面开始，仅使用物理失败判据，绝不推断已通过先前台阶。
        checked = advance(route, p, center, .02, clearance, half_width=PLATE_WIDTH/2)
        route[:, M.LEG_TICKS:M.SLIP_TICKS+1] = checked[:, M.LEG_TICKS:M.SLIP_TICKS+1]
        reason = checked[:, M.FAIL].long()
        physical = ((reason != Failure.NONE) & (reason != Failure.SKIP) & (reason != Failure.STALL)
                    & (reason != Failure.STOP) & (reason != Failure.TIME))
        failure = torch.where(active & physical, reason, failure)
        active = active & (failure == 0) & (steps < remaining)
        if not active.any():
            break
        q[:, :3] -= origin
        loaded = contacts(p, center, route, PLATE_WIDTH/2)[3]
        elapsed = first+i+1
        matched = next_frame(bank, clip, tick, elapsed, None, q[:, :3], _foot_positions(p, origin)[1], loaded)
        tick = torch.where(active, torch.where(bank.course[clip] == FLAT, elapsed, matched), tick)
        history = torch.cat((history[:, 1:], proprio(q, state.qvel, action)[:, None]), 1)
    return dict(final_tick=tick, failure=failure, policy_steps=steps, active_steps=int(steps.sum()), steps=i+1)
