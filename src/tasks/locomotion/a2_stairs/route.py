# Copyright (c) 2026-2027 zh
"""分阶段原路往返。离散记忆不参与反传，实际和想象只在物理输入上有区别。"""

import math
from enum import IntEnum

import torch

from ..go2_supermimic.mdp.a2_perception import supporting_feet
from ..go2_supermimic.mdp.reference_state import (
    ANGULAR_BODY, CONTACT_FOUND, FEET, FOOT_CONTACT_FORCE, FOOT_VELOCITY_XY, JOINT_OFFSET, LEG_CONTACT_FORCE,
    POSE, tracking_velocity, yaw_rotate_inverse,
)
from ..go2_supermimic.mdp.state_spec import CONTEXT_ORIGIN, PREVIOUS_ACTION


class Phase(IntEnum):
    APPROACH, UP, PLATFORM, STOP, RETURN, DOWN, EXIT, SUCCESS = range(8)


class Failure(IntEnum):
    NONE, FALL, HEADING, LANE, SKIP, LEG, DROP, STALL, STOP, TIME, UNDER, SLIDE = range(12)


class M(IntEnum):
    (PHASE, UP, DOWN, ORIGIN, BEST, ANCHOR, IDLE, HELD, BRAKE, CLOCK, LIMIT,
     FAIL, COUNT, RISE, TREAD, EDGE, FORWARD, REVERSE, LEG_TICKS, SLIP_TICKS) = range(20)


def initial(layout, speeds, dt, *, top_return=None):
    count, rise, tread = layout.unbind(1)
    edge = (count - 1).clamp_min(0) * tread / 2
    fwd, rev = speeds.unbind(1)
    # 四足离梯时参考点比立面多走约半米，回程需再经过这段距离。
    distance = 2 * edge
    limit = 1.5 * ((distance+5.5)/fwd + (distance+7.)/rev) + 5.
    m = layout.new_zeros(len(layout), len(M))
    m[:, M.COUNT:M.EDGE+1] = torch.stack((count, rise, tread, edge), 1)
    m[:, M.FORWARD:M.REVERSE+1] = speeds
    m[:, M.ORIGIN] = -edge-2.
    if top_return is not None:
        top = top_return & (count > 0)
        m[:, M.PHASE] = torch.where(top, float(Phase.RETURN), m[:, M.PHASE])
        m[:, M.UP] = torch.where(top, count, m[:, M.UP])
        m[:, M.ORIGIN] = torch.where(top, edge+1., m[:, M.ORIGIN])
        limit = torch.where(top, 1.5 * ((distance+4.5)/rev) + 5., limit)
    m[:, M.LIMIT] = (limit / dt).ceil()
    return m


def _foot_positions(p, origin):
    xyz = torch.cat((p[:, POSE][:, :2], p[:, -1:]), 1) - origin
    feet = xyz[:, None] + yaw_rotate_inverse(p[:, FEET].reshape(-1, 4, 3), -p[:, 72:73])
    return xyz, feet


def contacts(p, origin, m, half_width=1.1):
    xyz, feet = _foot_positions(p, origin)
    x, y, z = feet.unbind(-1)
    level = (((x + m[:, M.EDGE, None]) / m[:, M.TREAD, None]).floor() + 1).clamp_min(0)
    level = torch.minimum(level, m[:, M.COUNT, None])
    gap = z - .032 - level*m[:, M.RISE, None]
    loaded = supporting_feet(p) & (y.abs() <= half_width)
    return xyz, x, level, loaded & (gap.abs() <= .03), gap


@torch.no_grad()
def advance(m, p, origin, dt, clearance, *, terminate_contact=True, half_width=1.1,
            foot_margin=0., platform_distance=3., exit_distance=3., stop_at_exit=False):
    xyz, x, level, loaded, gap = contacts(p, origin, m, half_width)
    pos = xyz[:, 0]
    phase, edge, count = m[:, M.PHASE], m[:, M.EDGE], m[:, M.COUNT]
    returning = phase >= Phase.RETURN
    sign = torch.where(returning, -1., 1.)
    output = m.clone()
    output[:, M.CLOCK] += 1
    up = (phase <= Phase.UP) & (m[:, M.UP] < count)
    down = ((phase == Phase.RETURN) | (phase == Phase.DOWN)) & (m[:, M.DOWN] < count)
    target = torch.where(returning, count-m[:, M.DOWN]-1, m[:, M.UP]+1)
    hit = ((level == target[:, None]) & loaded).any(1)
    output[:, M.UP] += up & hit
    output[:, M.DOWN] += down & hit
    # 已越过待验台阶且所有脚均离开时，不能再靠折返补记。
    missed = (((level-target[:, None])*sign[:, None] > 0).all(1) & (up | down) & ~hit)
    supported = loaded.sum(1) >= 2
    top = (x >= edge[:, None] + foot_margin).all(1) & supported & (output[:, M.UP] == count)
    bottom = (x < -edge[:, None] - foot_margin).all(1) & supported & (output[:, M.DOWN] == count)
    flat = count == 0
    # 纯平地课程以机身过中线替代离梯。
    enter = (phase == Phase.APPROACH) & ((x >= -edge[:, None]).any(1) | flat)
    leave = (phase == Phase.UP) & torch.where(flat, pos >= 0, top)
    descend = (phase == Phase.RETURN) & (x < edge[:, None]).any(1)
    exit_stairs = (phase == Phase.DOWN) & torch.where(flat, pos <= 0, bottom)
    travel = sign * (pos - m[:, M.ORIGIN])
    platform = phase == Phase.PLATFORM
    braking = platform & (travel >= platform_distance-.5)
    stop = phase == Phase.STOP
    stable = (supported & (loaded.sum(1) >= 3) & (p[:, 4:6].norm(dim=1) < .05)
              & (p[:, ANGULAR_BODY].norm(dim=1) < .15) & (p[:, 72].abs() < math.radians(15))
              & (travel >= platform_distance) & (travel <= platform_distance+.25))
    output[:, M.HELD] = torch.where(stop & stable, m[:, M.HELD]+1, 0.)
    output[:, M.BRAKE] = torch.where(stop, m[:, M.BRAKE]+1, 0.)
    reverse = stop & (output[:, M.HELD] >= round(.5/dt))
    finish = (phase == Phase.EXIT) & (travel >= exit_distance) & supported
    if stop_at_exit:
        # 抵达终点后保持倒退方向的里程基准，停稳半秒后才进入成功态。
        parking = (phase == Phase.EXIT) & (travel >= exit_distance) & (travel <= exit_distance+.25)
        still = ((loaded.sum(1) >= 3) & (p[:, 4:6].norm(dim=1) < .05)
                 & (p[:, ANGULAR_BODY].norm(dim=1) < .15) & (p[:, 72].abs() < math.radians(15)))
        output[:, M.HELD] = torch.where(parking & still, m[:, M.HELD]+1, output[:, M.HELD])
        finish &= output[:, M.HELD] >= round(.5/dt)
    else:
        finish &= p[:, 4] < -.05
    output[:, M.PHASE] += (enter | leave | (platform & (travel >= platform_distance)) | reverse | descend | exit_stairs | finish)
    reset = leave | reverse | exit_stairs
    output[:, M.ORIGIN] = torch.where(reset, pos, m[:, M.ORIGIN])
    best = torch.maximum(m[:, M.BEST], travel)
    moved = best - m[:, M.ANCHOR] >= .08
    output[:, M.BEST] = torch.where(reset, 0., best)
    output[:, M.ANCHOR] = torch.where(reset, 0., torch.where(moved, best, m[:, M.ANCHOR]))
    output[:, M.IDLE] = torch.where(reset | stop | moved, 0., m[:, M.IDLE]+1)
    # 减速区保留进度底线，停止等待单独限时。
    idle_limit = torch.where(braking, round(5/dt), round(3/dt))
    if stop_at_exit:
        # MPC 在四足离梯后会短暂停稳再倒走，首个 8 cm 最慢需约 3.08 s。
        # 只给这一次起步 4 s，达标后、梯上和平地练习仍按原进度期限。
        restarting = (phase == Phase.EXIT) & ~flat & (m[:, M.ANCHOR] == 0)
        idle_limit = torch.where(restarting, round(4/dt), idle_limit)
    stalled = output[:, M.IDLE] >= idle_limit
    leg = p[:, LEG_CONTACT_FORCE].squeeze(1)
    output[:, M.LEG_TICKS] = torch.where(leg >= 5., m[:, M.LEG_TICKS]+1, 0.)
    slip = p[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2).norm(dim=2)
    sliding = ((slip > .18) & loaded).sum(1) >= 2
    output[:, M.SLIP_TICKS] = torch.where(sliding, m[:, M.SLIP_TICKS]+1, 0.)
    fail = output[:, M.FAIL]
    checks = [
        (Failure.FALL, (p[:, 3] > -math.cos(math.radians(58))) | (clearance <= 0) | (p[:, 0] < .16)),
        (Failure.HEADING, p[:, 72].abs() >= math.pi/6),
        (Failure.LANE, xyz[:, 1].abs() > .9),
    ]
    if terminate_contact:
        # 门控与终验对钻板和借腿硬判否；训练期改由可微碰阶代价和净阶奖励约束。
        checks.extend((
            (Failure.UNDER, ((gap < -.045) & supporting_feet(p)).any(1)),
            (Failure.LEG, output[:, M.LEG_TICKS] >= round(.10/dt)),
        ))
    checks.extend((
        (Failure.DROP, p[:, 6] < -1.),
        (Failure.SLIDE, output[:, M.SLIP_TICKS] >= round(.2/dt)),
        (Failure.SKIP, missed), (Failure.STALL, stalled),
        (Failure.STOP, (output[:, M.BRAKE] >= round(5/dt)) & ~reverse),
        (Failure.TIME, (output[:, M.CLOCK] >= m[:, M.LIMIT]) & ~finish),
    ))
    for reason, flag in checks:
        fail.masked_fill_(flag & (fail == 0), int(reason))
    output[:, M.PHASE] = torch.where(fail > 0, phase, output[:, M.PHASE])
    return output


def command(m, pos, *, previous=None):
    phase = m[:, M.PHASE]
    distance = pos - m[:, M.ORIGIN]
    # 保持 ETH 行走指令高于相位阈值，直到真正进入停稳区。
    speed = m[:, M.FORWARD]
    speed = torch.where(phase == Phase.PLATFORM, (speed*((3.-distance)*2).clamp_max(1.)).clamp_min(.16), speed)
    # 首次越线及越界回正时再向内走 4 cm，防止毫米级回弹反复触发纠偏。
    # 上一拍已发零指令，或机身已在合法窗口内开始停稳计时，维持停车。
    forward, backward = distance < 3., distance > 3.25
    if previous is not None:
        moving = m[:, M.HELD] == 0
        forward |= moving & (previous > 0.) & (distance < 3.04)
        backward |= moving & (previous < 0.) & (distance > 3.21)
    correction = torch.where(forward, .16, torch.where(backward, -.16, 0.))
    speed = torch.where(phase == Phase.STOP, correction, speed)
    return torch.where(phase >= Phase.RETURN, -m[:, M.REVERSE], speed)


def guidance(route, physical, origin, *, eth=False, previous=None):
    """路线控制器使用相对里程和航向，策略只接收有界的三轴指令。"""
    x, y = (physical[:, POSE.start:POSE.start+2] - origin[:, :2]).unbind(1)
    yaw = physical[:, 72]
    vx = command(route, x, previous=previous)
    if eth:
        # ETH 策略内部已进行航向和横偏反馈，保持纵向原始指令。
        zero = torch.zeros_like(vx)
        return torch.stack((vx, zero, zero), -1)
    vy = (-.8*y - vx*yaw.sin()).clamp(-.18, .18)
    wz = (-1.5*yaw).clamp(-.45, .45)
    return torch.stack((vx, vy, wz), -1)


def _stair_coordinate(x, m):
    """踏面中心间的连续势差，脚跨过台阶棱时斜率最大，离开楼梯后饱和。"""
    u = (x + m[:, M.EDGE, None]) / m[:, M.TREAD, None]
    edge = (u + .5).floor()
    t = u - edge + .5
    coordinate = (edge + t.square()*(3. - 2.*t)).clamp_min(0.)
    return torch.minimum(coordinate, m[:, M.COUNT, None]), edge


def _follow_through(m, confirmed, old_x, old_z, x, z, level, loaded, eligible):
    """逐足计算已确认级的跟进势差。单级势在 [0, 1]，原路退回全额扣除。"""
    # 与 Flight 的级数上限一致。前后共用步进前的级数，首足落地不会给其余脚凭空记分。
    k = torch.arange(40, device=x.device)[None, None, :]
    active = k < confirmed[..., None]
    front = k * m[:, None, M.TREAD, None] - m[:, None, M.EDGE, None]
    rise = m[:, None, M.RISE, None]

    def parts(px, pz):
        # 提前 30 cm 开始引导，越棱 5 cm 后水平项饱和。给接触压缩留出 3 cm。
        reach = ((px[..., None] - front + .30) / .35).clamp(0., 1.)
        lift = ((pz[..., None] - k * rise + .03) / (rise + .03)).clamp(0., 1.)
        return reach, lift

    u0, h0 = parts(old_x, old_z)
    u1, h1 = parts(x, z)
    delta = u1 * h1 - u0 * h0
    # 贴地、承重时只认足底升高，不能用水平拖步换分。腾空时最多预支一半势差。
    landed = loaded[..., None] & (level[..., None] == k + 1)
    near = loaded[..., None] | (z[..., None] - k * rise < .015)
    credit = torch.where(near, torch.minimum(delta, u1 * (h1 - h0)), delta)
    credit = credit.clamp_min(0.) * (.5 + .5 * landed) * eligible[..., None]
    return (torch.minimum(delta, credit) * active).sum(-1)


def _foot_feedback(before, p, origin, m, x, level, loaded, gap, direction, progress, clean, failed):
    """只有腾空前摆、无碰腿钻板且另有支撑的脚可获跨棱收益，回撤扣回完整势差。"""
    velocity = p[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2)
    speed2 = velocity.square().sum(2)
    # 承重脚及贴近地面的滑行脚都计入。冻结权重，避免靠调整触地概率逃避滑移梯度。
    near = (loaded | (gap.abs() < .015)).to(p.dtype)
    slip = (near * speed2/(speed2 + .15**2)).sum(1) / near.sum(1).clamp_min(1.)
    swing = (1. - p[:, CONTACT_FOUND].clamp(0., 1.)) * (velocity[..., 0]*direction[:, None]/.25).clamp(0., 1.)
    supported = loaded.any(1)
    # 未举脚前摆最多保留 15% 进度，失去全部支撑不给正分，回撤全额扣除。
    lift = (swing * (gap/.035).clamp(0., 1.)).amax(1)
    quality = supported * (.15 + .85*lift) * (1. - slip)
    walking = torch.minimum(progress, progress * quality)

    old_feet = _foot_positions(before.physical, origin)[1]
    old_x = old_feet[..., 0]
    old, _ = _stair_coordinate(old_x, m)
    new, edge = _stair_coordinate(x, m)
    confirmed = torch.where(m[:, M.PHASE] == Phase.UP, m[:, M.UP], 0.)[:, None]
    # 原跨棱势只保留未确认级。倒退时 confirmed 为零，完整沿用原反馈。
    crossing = ((new-confirmed).clamp_min(0.) - (old-confirmed).clamp_min(0.)) * direction[:, None]
    above = gap + (level-edge) * m[:, M.RISE, None]
    clearance = (above / (m[:, M.RISE, None]+.02)).clamp(0., 1.)
    other = loaded.sum(1, keepdim=True) > loaded.long()
    earned = crossing * clearance * swing * other * clean[:, None] * progress.relu()[:, None]
    follow = _follow_through(m, confirmed, old_x, old_feet[..., 2] - .032,
                             x, gap + level * m[:, M.RISE, None], level, loaded,
                             other & (clean & ~failed)[:, None])
    return walking, slip, (torch.minimum(crossing, earned) + follow).mean(1)


def rewards(task, before, action, final, *, failure_probability=None, half_width=1.1, parking=None):
    m, nxt = task.route(before), task.route(final)
    p = final.physical
    phase = m[:, M.PHASE]
    dt = task.dt
    stop = phase == Phase.STOP
    if parking is not None:
        stop = stop | parking
    stair = ((phase == Phase.UP) | (phase == Phase.DOWN)) & (m[:, M.COUNT] > 0)
    flat = ~stair
    dx = p[:, POSE.start]-before.physical[:, POSE.start]
    speed = before.command[:, 0]
    direction = torch.where(phase >= Phase.RETURN, -1., 1.)
    progress = (dx * direction / (dt*speed.abs().clamp_min(.1))).clamp(max=1.)
    origin = final.context[:, CONTEXT_ORIGIN]
    _, x, level, loaded, gap = contacts(p, origin, m, half_width)
    under = ((gap < -.045) & supporting_feet(p)).any(1)
    clean = (p[:, LEG_CONTACT_FORCE].squeeze(1) < 5.) & ~under
    walking, slip, edge = _foot_feedback(before, p, origin, m, x, level, loaded, gap, direction, progress,
                                        clean, nxt[:, M.FAIL] != Failure.NONE)
    q = p[:, JOINT_OFFSET] + task.default_joint_pos
    lower, upper = task.joint_limits.unbind(1)
    if failure_probability is None:
        failure_probability = nxt[:, M.FAIL] != Failure.NONE
    velocity_error = (tracking_velocity(p) - before.command).square()
    # 楼梯段欠速产生连续可微代价，消除 0.64s 想象内原地停滞的零代价区。
    deficit = (speed.abs() - p[:, 4] * direction).relu() / speed.abs().clamp_min(.1)
    # 速率乘 dt。跨棱按势差，承重、成功与失败只计触发拍。
    return {
        "progress": dt * (~stop) * walking,
        "edge": .16 * (~stop) * edge,
        "step": .25 * clean * (nxt[:, M.UP:M.DOWN+1]-m[:, M.UP:M.DOWN+1]).sum(1),
        "finish": 5. * (nxt[:, M.PHASE] == Phase.SUCCESS),
        "failure": -3. * failure_probability,
        "tracking": -dt * flat * (velocity_error[:, 0]*8).clamp(max=1.)
                    - dt * (velocity_error[:, 1]*4 + velocity_error[:, 2]).clamp(max=1.),
        "stall": -dt * stair * (.35 * deficit.clamp_max(1.5).square()),
        "stop": -dt * stop * (velocity_error.sum(1) + p[:, 6:9].square().sum(1)),
        "route": -dt * ((p[:, 71]-final.context[:, CONTEXT_ORIGIN.start+1]).square()+1.-p[:, 72].cos()),
        "collision": -dt * (1.2 * torch.tanh(p[:, 121]/30.) + (-gap-.02).relu().sum(1)*8.),
        "drop": -dt * (-p[:, 6]-.6).relu().square()*4,
        "impact": -dt * (p[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3).norm(dim=2)-600.).relu().sum(1)/100.,
        "slip": -.8 * dt * slip,
        "joints": -dt * ((lower-q).relu()+(q-upper).relu()).sum(1),
        "smooth": -.02*dt*(action-before.memory[:, PREVIOUS_ACTION]).square().mean(1),
    }
