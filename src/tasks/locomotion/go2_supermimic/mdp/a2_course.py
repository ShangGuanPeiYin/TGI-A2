# Copyright (c) 2026-2027 zh
"""内容：A2 速度课程的命令、奖励率与物理验收尺度。"""

import math

import torch

from .reference_state import (
    ANGULAR_BODY, CONTACT_FOUND, FEET, FOOT_CONTACT_FORCE, FOOT_VELOCITY_XY, GRAVITY, JOINT_OFFSET,
    JOINT_TORQUE, JOINT_VELOCITY, KNEES, LEG_CONTACT_FORCE, POSE, VELOCITY_HEADING, yaw_rotate_inverse,
)
from .state_spec import AIR_TIME, CONTACT, CONTACT_TIME, CONTEXT_DIM, CONTEXT_ORIGIN, PREVIOUS_ACTION, PREVIOUS_PREVIOUS_ACTION
from .a2_route import route_errors


FAMILIES = ("flat", "rough", "open_stairs")
RISES = (.04, .08, .11, .14, .17, .20)
TREADS = (.34, .31, .28, .25, .225, .20)
COUNT = 6
APPROACH = .95
HALF_WIDTH = 1.1
THICKNESS = .025
FLAT_GOAL = 2.
REWARD_SCALES = {
    "track_linear_velocity": 2.5,
    "command_progress": 1.8,
    "track_angular_velocity": .45,
    "body_orientation_l2": -.4,
    "body_ang_vel": -.12,
    "action_rate_l2": -.10,
    "joint_pos_limits": -.35,
    "mechanical_power": -.08,
    "leg_collision": -.3,
    "is_terminated": -150.,
}


ETH_REWARD_SCALES = {**REWARD_SCALES, "command_progress": 1., "cross_track": -1.,
                     "foot_slip": -.3, "residual_magnitude": -.05}


ROUTE_REWARD_SCALES = {**ETH_REWARD_SCALES, "cross_track": -1., "route_recovery": 1.,
                       "route_heading": -.45}

V2_REWARD_SCALES = {
    **ROUTE_REWARD_SCALES,
    "track_linear_velocity": 2., "command_progress": 2., "track_angular_velocity": .35,
    "cross_track": -.5, "route_recovery": .5, "route_heading": -.25,
    "body_orientation_l2": -.15, "residual_magnitude": -.01, "is_terminated": -100.,
    "stair_height_progress": 1., "rear_edge_clearance": .75,
}


V4_REWARD_SCALES = {
    **V2_REWARD_SCALES,
    "command_progress": 1.2, "stair_height_progress": 1.2, "foot_slip": -.60,
    "short_swing": -3., "smoothness": -.45, "descent_overspeed": -1.5,
    "front_edge_clearance": .90, "under_tread": -1.2,
}


V5_REWARD_SCALES = {**V4_REWARD_SCALES, "short_stance": -3., "joint_acc_l2": -.45}
TROT_SCALES = dict(stair_pair=-.65, stair_timing=-.50, stair_support=-1.1, stair_transfer=-1.2,
                   stair_pitch=-.50, down_leg_contact=-.90)


def configure_v2_rewards(cfg):
    for name, value in V2_REWARD_SCALES.items():
        setattr(cfg.reward.scales, name, value)


def front_shank_dz(physical):
    """左右前膝相对同侧足心的竖直高度，真实状态和想象状态均仅消除了偏航。"""
    return (physical[..., KNEES] - physical[..., FEET]).unflatten(-1, (4, 3))[..., :2, 2]


def course_reward_scales(cfg):
    if cfg.experiment.route_tracking:
        if cfg.terrain.course_v6:
            return {**V5_REWARD_SCALES, **({"foot_impact": cfg.reward.scales.foot_impact} if cfg.terrain.tgi else {}), **(TROT_SCALES if cfg.terrain.trot_course else {}),
                    "front_leg_clearance": cfg.reward.scales.front_leg_clearance,
                    "flat_front_shank": cfg.reward.scales.flat_front_shank,
                    "up_leg_contact": cfg.reward.scales.up_leg_contact}
        if cfg.terrain.course_v4:
            return V5_REWARD_SCALES if cfg.terrain.course_v5 else V4_REWARD_SCALES
        if cfg.terrain.course_v3:
            return {**V2_REWARD_SCALES, "stair_height_progress": cfg.reward.scales.stair_height_progress}
        return V2_REWARD_SCALES if cfg.terrain.course_v2 else ROUTE_REWARD_SCALES
    return ETH_REWARD_SCALES if cfg.experiment.eth_residual else REWARD_SCALES


def route_lateral_cost(error):
    """横偏的平滑距离（米），出生线上为零，大偏差处仍具有指向中心的梯度。"""
    smooth_m = torch.sqrt(error.square() + .05**2) - .05
    return smooth_m / (1. + smooth_m / 4.)


def configure_eth_course(cfg):
    """完整平地回合和双段上下楼梯在同一张地图上，以便晋级后连续采集。"""
    cfg.terrain.stair_flight_steps = (3, 3)
    cfg.terrain.stair_landing_m = 1.
    cfg.terrain.patch_size_m = (18., 8.)
    cfg.terrain.field_half_m = 9.5
    cfg.terrain.num_cols = 4
    cfg.env.episode_length_s = 24.
    scales = ROUTE_REWARD_SCALES if cfg.experiment.route_tracking else ETH_REWARD_SCALES
    for name, value in scales.items():
        setattr(cfg.reward.scales, name, value)


def configure_course(cfg):
    """所有等级使用同一奖赏；困难来自实际台阶尺寸、崎岖程度和测得的表现。"""
    cfg.terrain.stairs_only = False
    cfg.terrain.stair_flight_steps = (COUNT,)
    cfg.terrain.stair_landing_m = 0.
    cfg.reward.scales.cross_track = cfg.reward.scales.residual_magnitude = 0.
    cfg.reward.scales.route_recovery = cfg.reward.scales.route_heading = 0.
    cfg.reward.scales.stair_height_progress = cfg.reward.scales.rear_edge_clearance = 0.
    cfg.terrain.mode = "rough"
    cfg.env.episode_length_s = 12.
    cfg.terrain.patch_size_m = (8., 8.)
    cfg.terrain.core_rows = len(RISES)
    cfg.terrain.num_cols = len(FAMILIES)
    cfg.terrain.outer_flat_width_m = .5
    cfg.terrain.field_half_m = 4.5
    cfg.terrain.field_resolution_m = .025
    cfg.terrain.seed = 42
    cfg.reset.base_offset = {"pose_range": {"x": (-.12, .12), "y": (-.10, .10),
                                             "z": (.005, .025), "yaw": (-.10, .10)},
                             "velocity_range": {}}
    cfg.commands.initial_ranges = ((.35, .65), (-.035, .035), (-.35, .35))
    cfg.commands.resampling_time = (4., 7.)
    cfg.commands.heading_range = (-.10, .10)
    cfg.commands.heading_control_stiffness = 1.
    cfg.commands.rel_standing_envs = 0.
    cfg.commands.rel_forward_envs = 0.
    cfg.reward.tracking_linear_frame = "heading"
    cfg.reward.tracking_linear_variance = .15
    cfg.reward.tracking_angular_variance = .20
    cfg.reward.min_clearance = .18
    cfg.reward.fall_angle = math.radians(58.)
    cfg.reward.fall_softness_deg = 5.
    for name in cfg.to_dict()["reward"]["scales"]:
        setattr(cfg.reward.scales, name, 0.)
    for name, value in REWARD_SCALES.items():
        setattr(cfg.reward.scales, name, value)


def _gait_terms(state, action, next_state, weight, terms, dt, v5):
    """触地结算摆动，离地结算支撑。想象中按条件时长计算，概率不变不重复计费。"""
    previous = state.memory[:, CONTACT]
    delta = next_state.memory[:, CONTACT] - previous

    def short_phase(event, timer, probability, minimum):
        duration = timer / probability.clamp_min(1e-5)
        short = event * (1. - duration / minimum).relu() * (timer > 0.)
        return weight * short.mean(-1)

    terms["short_swing"] = short_phase(delta.relu(), state.memory[:, AIR_TIME], 1. - previous, .16 if v5 else .14)
    if v5:
        terms["short_stance"] = short_phase((-delta).relu(), state.memory[:, CONTACT_TIME], previous, .18)
        # 统一取控制周期速度差，避免真实端最后一个仿真子步与想象端预测加速度不一致。
        acceleration = (next_state.physical[:, JOINT_VELOCITY] - state.physical[:, JOINT_VELOCITY]) / dt
        square = acceleration.square()
        terms["joint_acc_l2"] = weight * (square / (square + 60.**2)).mean(-1)
    second = action - 2. * state.memory[:, PREVIOUS_ACTION] + state.memory[:, PREVIOUS_PREVIOUS_ACTION]
    change = second.square()
    terms["smoothness"] = weight * (change / (change + .5**2)).mean(-1)


def _tapered_distance(remaining):
    """终点前 15 cm 线性收窄进度梯度，终点以外不累计位移。"""
    return (remaining - .15).relu() + remaining.clamp(0., .15).square() / .30


def _front_leg_costs(task, state, feet, origin, edge, right, top, rise, loaded, up):
    """以前腿到各踏板前缘和上表面的余量提前反馈，避免朝踏板下方绕行。"""
    yaw = state.physical[:, POSE.stop - 1]
    relative = state.physical[:, KNEES].reshape(-1, 4, 3)[:, :2]
    knees = task.world_position(state)[:, None] + yaw_rotate_inverse(relative, -yaw[:, None])
    front = feet[:, :2]
    points = torch.cat((knees, torch.lerp(knees, front, .5), torch.lerp(knees, front, .8)), 1)
    px = points[:, :, 0:1] - origin[:, None, :1]
    dx = torch.maximum(edge[:, None] - px, px - right[:, None]).relu()
    dz = points[:, :, 2:3] - top[:, None]
    # 6 cm 内线性收窄水平影响。板面以下继续鼓励抬腿，排除填充段。
    proximity = (1. - dx / .06).relu() * (right > edge)[:, None]
    short = (.06 - dz).relu()
    clearance = (proximity * (short / (.03 + short))).amax((1, 2))

    x = front[:, :, 0:1] - origin[:, None, :1]
    over = (x >= edge[:, None]) & (x < right[:, None]) & (rise > 0.)[:, None]
    # 足底位于踏板上方 4 cm 内即按接近支撑计费，悬空高摆不锁死前腿。
    low = (front[:, :, 2:3] - .032 - top[:, None]) < .04
    exposed = (over & (loaded[:, :2, None] | low)).any(-1)
    deficit = ((.12 - front_shank_dz(state.physical)) / .24).clamp(0., 1.6)
    return up * (deficit * exposed).amax(-1), up * clearance


def _trot_terms(state, next_state, terms, active, down, tread, slope, exposure, dt):
    """以真实接触事件为相位原点。每个对角组摆动一次前进一个踏面，允许四足交接。"""
    def support(sample):
        # 想象用可导的接触概率和竖向载荷，避免把擦边当成已站稳。
        from .a2_perception import MIN_SUPPORT_N, MAX_SIDE_FRICTION
        force = sample.physical[:, FOOT_CONTACT_FORCE].unflatten(-1, (4, 3))
        load = -force[..., 2]
        margin = load - MAX_SIDE_FRICTION * force[..., :2].norm(dim=-1)
        bearing = ((load - MIN_SUPPORT_N) / (15. - MIN_SUPPORT_N)).clamp(0., 1.)
        return sample.physical[:, CONTACT_FOUND].clamp(0., 1.) * bearing * (margin / MIN_SUPPORT_N).clamp(0., 1.)

    old, new = support(state), support(next_state)
    fl, fr, rl, rr = new.unbind(-1)
    terms["stair_pair"] = active * .5 * ((fl - rr).square() + (fr - rl).square())
    terms["stair_support"] = active * (2. - new.sum(-1)).clamp(0., 1.)
    # 另一对角组须已持续接触，且释放前后两拍都有真实承重余量。
    previous = state.memory[:, CONTACT]
    overlap = torch.where(down, .10, .08)
    held = state.memory[:, CONTACT_TIME] / previous.clamp_min(1e-5)
    stable = torch.minimum(old, new) * (held / overlap[:, None]).clamp(0., 1.)
    a, b, c, d = stable.unbind(-1)
    release = (old - new).relu()
    terms["stair_transfer"] = active * (release * (1. - torch.stack((b*c, a*d, a*d, b*c), -1))).amax(-1)

    # 同一只脚的支撑和摆动计时构成周期，不额外引入会在接近区失步的开环相位。
    period = tread / state.command[:, 0].abs().clamp_min(.1)
    period = torch.where(down, period.clamp(.83, 1.12), period.clamp(.67, 1.))
    stance = torch.where(down, .67, .64)
    delta = next_state.memory[:, CONTACT] - previous

    def phase_cost(timer, probability, event, target):
        ratio = timer / (probability.clamp_min(1e-5) * target[:, None])
        # 提前结束按事件扣至多 0.16 秒等效代价，外层统一乘 dt。超时仍逐拍扣。
        early = event * (.90 - ratio).relu() * (timer > 0.) * (.16 / dt)
        late = probability * (ratio - 1.15).clamp(0., 1.)
        return (early + late).mean(-1)

    hold = phase_cost(state.memory[:, CONTACT_TIME], previous, (-delta).relu(), period * stance)
    swing = phase_cost(state.memory[:, AIR_TIME], 1. - previous, delta.relu(), period * (1. - stance))
    # 对角两足同相时也约束相位起点，减少前足反复试探。允许两拍落地误差。
    def mismatch(timer, probability):
        duration = timer / probability.clamp_min(1e-5)
        delta = (duration[:, :2] - duration[:, 2:].flip(1)).abs()
        together = probability[:, :2] * probability[:, 2:].flip(1)
        return (together * ((delta - .04) / .20).clamp(0., 1.)).mean(-1)

    lag = mismatch(state.memory[:, CONTACT_TIME], previous) + mismatch(state.memory[:, AIR_TIME], 1. - previous)
    terms["stair_timing"] = active * (hold + swing + .4 * lag)
    # 前后足在航向系中的实际支撑连线确定抬头参考。对角支撑不足时退回有界坡度参考。
    feet = next_state.physical[:, FEET].reshape(-1, 2, 2, 3)
    loads = new.reshape(-1, 2, 2)
    weight = loads.sum(-1)
    centers = (feet * loads[..., None]).sum(2) / weight.clamp_min(1e-4)[..., None]
    line = centers[:, 0] - centers[:, 1]
    span = torch.hypot(line[:, 0].clamp_min(.20), line[:, 2])
    actual = (line[:, 2] / span).clamp_min(0.)
    geometric = torch.where(weight.amin(1) > .5, actual, slope)
    # 参考值不向腿部反传，防止靠压低前脚调低目标。最大抬头参考约 37°。
    target = torch.minimum(.5 * (slope + geometric), slope).clamp_max(.60).detach()
    pitch, roll = next_state.physical[:, GRAVITY][:, :2].unbind(-1)
    # 倒退时机头同样朝坡顶。坡度在进出梯段平滑衔接，横滚和原终止条件保持。
    error = (pitch + target * exposure).abs()
    terms["stair_pitch"] = active * torch.tanh((error - .10).relu() / .5)
    terms["body_orientation_l2"] = torch.where(active, roll.square() + pitch.relu().square(),
                                               terms["body_orientation_l2"])
    terms["down_leg_contact"] = (active & down) * terms["leg_collision"]


def stair_tracking_factor(active, command, elapsed, route_speed):
    """只在长时间未刷新 8 cm 进度时衰减跟踪收益，倒退下楼也沿世界 +X。"""
    def smooth(x):
        x = x.clamp(0., 1.)
        return x.square() * (3. - 2. * x)

    dwell = smooth((elapsed - .24) / .32)
    moving = smooth((route_speed + .02) / .12)
    return torch.where(active & (command.abs() > .15), 1. - dwell * (1. - moving), 1.)


def _stair_progress(task, state, next_state, origin, terms, velocity, loaded):
    """沿实际板边计算有支撑的进展与摆动越缘净空。"""
    segments, stairs, down = task.surface.route_geometry(origin)
    edge, right, top = segments[:, 1:].unbind(-1)
    previous_top = segments[:, :-1, 2]
    rise = (top - previous_top).abs()
    # 上下行都沿 +x 行走。用每条边缘附近的平滑高度势差，原地起跳不增加进度。
    before_x = state.physical[:, POSE.start] - origin[:, 0]
    after_x = next_state.physical[:, POSE.start] - origin[:, 0]
    before = torch.sigmoid((before_x[:, None] - edge) / .075)
    after = torch.sigmoid((after_x[:, None] - edge) / .075)

    def foot_positions(sample):
        relative = sample.physical[:, FEET].reshape(-1, 4, 3)
        yaw = sample.physical[:, POSE.stop - 1]
        return task.world_position(sample)[:, None] + yaw_rotate_inverse(relative, -yaw[:, None])

    feet = foot_positions(next_state)
    x = feet[..., 0] - origin[:, :1]
    sole = feet[..., 2] - .032
    contact = next_state.physical[:, CONTACT_FOUND].clamp(0., 1.)
    # 对应台阶顶面的真实接触或想象接触概率。到达新高度后，退回仍须归还势差。
    aligned = torch.exp(-((sole[..., None] - top[:, None]) / .035).square())
    on_tread = (torch.sigmoid((x[..., None] - edge[:, None]) / .01)
                * torch.sigmoid((right[:, None] - x[..., None]) / .01))
    in_lane = torch.sigmoid((HALF_WIDTH - (feet[..., 1] - origin[:, 1:2]).abs()) / .01)
    bearing = loaded if task.cfg.terrain.course_v6 else contact
    support = ((bearing * in_lane)[..., None] * aligned * on_tread).amax(1)
    change = (after - before) * rise
    height_rate = torch.minimum(change, change * support).sum(-1) / (.25 * task.dt)
    # 前后跨越同一边缘的势差抵消，只有足底净空充足的前摆才可获得完整收益。
    legs = slice(None) if task.cfg.terrain.course_v4 else slice(2, None)
    old_x = foot_positions(state)[:, legs, 0] - origin[:, :1]
    old_edge = torch.sigmoid((old_x[..., None] - edge[:, None]) / .05)
    new_edge = torch.sigmoid((x[:, legs, None] - edge[:, None]) / .05)
    clearance = sole[:, legs, None] - torch.maximum(top, previous_top)[:, None]
    swing = (1. - contact[:, legs, None]) * in_lane[:, legs, None] * torch.sigmoid((clearance - .02) / .025)
    forward = ((after_x - before_x) / (.25 * task.dt)).clamp(0., 1.)
    active = (rise > 0.)[:, None]
    crossing = (new_edge - old_edge) * active
    earned = crossing * swing * forward[:, None, None]
    if task.cfg.terrain.course_v4:
        # 腾空不能获得越缘奖励；只在前进中限制收益，撤回时仍扣完整势差。
        other_support = loaded.sum(-1, keepdim=True) > loaded.long()
        earned = earned * other_support[..., None]
    credit = torch.minimum(crossing, earned).sum(-1)

    if task.cfg.terrain.course_v4:
        # 单拍最多回扣一个完整台阶，覆盖实测单拍回退，避免慢进快退利用正负限幅。
        max_rise = .22 if task.cfg.terrain.course_v6 else .20
        terms["stair_height_progress"] = stairs * height_rate.clamp(-max_rise / (.25 * task.dt), 1.)
        # 前足已经进入踏板下方时也持续计代价，不要求它与板面发生接触。
        if task.cfg.terrain.course_v6:
            leading = torch.where(down[:, None], sole[:, 2:], sole[:, :2])
            front_x = torch.where(down[:, None], x[:, 2:], x[:, :2])[..., None]
        else:
            leading, front_x = sole[:, :2], x[:, :2, None]
        depth = (top[:, None] - leading[..., None] - .045).relu()
        inside = torch.minimum(front_x - edge[:, None], right[:, None] - front_x)
        # 仅在实际踏板内侧过渡，不把相邻上一级的高度外推到当前支撑面。
        under = depth / (depth + .035) * (inside / .02).clamp(0., 1.) * (top > 0.)[:, None]
        terms["under_tread"] = stairs * under.amax(-1).mean(-1)
        # 过缘只给前进且抬足的部分，回退按完整势差扣回。逐足限幅避免不同足相互掩盖。
        rate = credit.clamp(-1., 5. * task.dt) / (5. * task.dt)
        terms["front_edge_clearance"] = stairs * rate[:, :2].mean(-1)
        terms["rear_edge_clearance"] = stairs * rate[:, 2:].mean(-1)

        if task.cfg.terrain.course_v6:
            up = stairs & ~down
            if task.cfg.terrain.posture_course:
                terms["flat_front_shank"], terms["front_leg_clearance"] = _front_leg_costs(
                    task, next_state, feet, origin, edge, right, top, rise, loaded, up)
                # 仅上行临边放宽抬头，保留横滚、低头与跌倒约束。
                pitch, roll = next_state.physical[:, GRAVITY][:, :2].unbind(-1)
                near = ((before_x[:, None] - edge).abs() <= .5) & (rise > 0.)
                slope = rise[:, 0] / torch.hypot(rise[:, 0], right[:, 0] - edge[:, 0]).clamp_min(.01)
                allowance = slope.clamp_min(math.sin(math.radians(15.)))
                relaxed = (roll.square() + (-pitch - allowance).relu().square()).clamp_max(1.)
                terms["body_orientation_l2"] = torch.where(
                    up & near.any(-1) & (pitch < 0.), relaxed, terms["body_orientation_l2"])
            else:
                on_steps = (x[:, :2] >= edge[:, :1]) & (x[:, :2] < edge[:, -1:])
                stance = loaded[:, :2] & on_steps & up[:, None]
                deficit = (.12 - front_shank_dz(next_state.physical)).relu()
                cost = deficit / (.12 + deficit)
                terms["flat_front_shank"] = (cost * stance).sum(-1) / stance.sum(-1).clamp_min(1)
                terms["front_leg_clearance"] = torch.zeros_like(before_x)
            # 即使只用小腿顶板、足端没有承重，也要计入腿部碰撞。
            terms["up_leg_contact"] = (stairs & ~down) * terms["leg_collision"]
            allowance = .10 if task.cfg.terrain.trot_course else .25
            fast = ((after_x - before_x) / task.dt - state.command[:, 0].abs() - allowance).relu()
        else:
            fast = (velocity[:, 0] - state.command[:, 0] - .25).relu()
        # 过快下冲时减去正向进度；后退仍按原值扣分。
        drop = (-next_state.physical[:, VELOCITY_HEADING.stop - 1] - task.cfg.reward.descent_drop_speed).relu()
        excess = fast.square() + drop.square()
        risk = down * excess / (excess + .4**2)
        terms["descent_overspeed"] = risk
        if task.cfg.terrain.course_v6:
            if task.cfg.terrain.trot_course:
                gap = (before_x[:, None] - edge).abs().masked_fill(rise <= 0., torch.inf).amin(-1)
                active = stairs & (gap <= .5)
                if task.cfg.terrain.tgi:
                    # 只奖励越过历史最远点的推进，反复摆回同一位置不能恢复跟踪收益。
                    farthest, _, ticks = state.memory[:, task.stall_memory].unbind(-1)
                    elapsed = ticks * task.dt
                    speed = (next_state.physical[:, POSE.start] - farthest) / task.dt
                    factor = stair_tracking_factor(active, state.command[:, 0], elapsed, speed)
                    for key in ("track_linear_velocity", "track_angular_velocity"):
                        terms[key] = terms[key] * factor
                tread = right[:, 0] - edge[:, 0]
                exposure = ((.45 - gap) / .32).clamp(0., 1.)
                _trot_terms(state, next_state, terms, active, down, tread, slope, exposure, task.dt)
                # 不足两足时抑制抢进度，仍保留全部负进度惩罚。
                risk = torch.maximum(risk, terms["stair_support"])
                risk = torch.maximum(risk, .8 * terms["down_leg_contact"])
            if task.cfg.terrain.posture_course:
                # 非足接触只扣正收益，负进度和原有倒退制动保持不变。
                risk = torch.maximum(risk, .8 * terms["up_leg_contact"])
            wrong = route_errors(next_state, True)[0].cos() <= 0.
            risk = torch.where(wrong, 1., risk)
        for key in ("command_progress", "stair_height_progress", "front_edge_clearance", "rear_edge_clearance"):
            terms[key] = terms[key] - risk * terms[key].relu()
    else:
        rear_rate = credit.mean(-1) / (5. * task.dt)
        terms["stair_height_progress"] = stairs * height_rate.clamp(-1., 1.)
        terms["rear_edge_clearance"] = stairs * rear_rate.clamp(-1., 1.)
    if task.cfg.terrain.course_v5:
        # 仅在足端可能接近的有效变高边缘放松步态代价，排除平台和补齐段。
        near_edge = ((before_x[:, None] - edge).abs() <= .5) & (rise > 0.)
        return stairs & near_edge.any(-1)
    return stairs


def reward_terms(task, state, action, next_state, failure, decision_frame=None):
    """主项使用真实位移及速度；辅助项饱和，避免想象中的力/速度异常主导反传。"""
    cfg = task.cfg.reward
    physical = next_state.physical
    target = state.command
    velocity = task.tracking_velocity(next_state)
    yaw = state.physical[:, POSE][:, 2]
    dx, dy = (physical[:, POSE][:, :2] - state.physical[:, POSE][:, :2]).unbind(-1)
    distance = torch.stack((yaw.cos() * dx + yaw.sin() * dy, -yaw.sin() * dx + yaw.cos() * dy), -1)
    target_speed = target[:, :2].norm(dim=-1)
    along_speed = (distance * target[:, :2]).sum(-1) / (task.dt * target_speed.clamp_min(.1))
    origin = state.context[:, CONTEXT_ORIGIN]
    remaining = task.surface.progress_goal(origin) - (state.physical[:, POSE.start] - origin[:, 0])
    # 终点后的想象步不继续领取前进奖励；真实环境在站稳后关闭回合。
    goal_factor = (remaining / .15).clamp(0, 1)
    joint = physical[:, JOINT_OFFSET] + task.default_joint_pos
    lower, upper = task.joint_limits.unbind(-1)
    limits = ((lower - joint).clamp_min(0) + (joint - upper).clamp_min(0)).sum(-1)
    terms = {
        "track_linear_velocity": torch.exp(-(velocity[:, :2] - target[:, :2]).square().sum(-1) / cfg.tracking_linear_variance),
        "command_progress": torch.tanh(along_speed * goal_factor / target_speed.clamp_min(.2)),
        "track_angular_velocity": torch.exp(-(velocity[:, 2] - target[:, 2]).square() / cfg.tracking_angular_variance),
        "body_orientation_l2": physical[:, GRAVITY][:, :2].square().sum(-1).clamp(max=1),
        "body_ang_vel": torch.tanh(physical[:, ANGULAR_BODY][:, :2].square().sum(-1)),
        "action_rate_l2": torch.tanh((action - state.memory[:, PREVIOUS_ACTION]).square().mean(-1)),
        "joint_pos_limits": torch.tanh(limits / .2),
        "mechanical_power": torch.tanh((physical[:, JOINT_TORQUE] * physical[:, JOINT_VELOCITY]).abs().mean(-1) / 60.),
        "leg_collision": torch.tanh(physical[:, LEG_CONTACT_FORCE].squeeze(-1).clamp_min(0) / 120.),
        "is_terminated": failure.float(),
    }
    if task.cfg.experiment.eth_residual:
        from .a2_perception import supporting_feet
        vx = target[:, 0]
        support = supporting_feet(physical)
        if task.cfg.terrain.course_v4:
            progress = _tapered_distance(remaining) - _tapered_distance(remaining - dx)
            distance_goal = vx.abs().clamp_min(.05) * task.dt
            if task.cfg.terrain.course_v6:
                # 倒退下行仍沿路线 +X，回退的势差必须扣回。
                progress = torch.minimum(progress, progress * support.any(-1))
            else:
                progress = progress * vx.sign()
            terms["command_progress"] = torch.where(vx.abs() > .05,
                (progress.clamp_min(-.2) / distance_goal).clamp_max(1.), 0.)
        else:
            terms["command_progress"] = goal_factor * torch.where(vx.abs() > .05,
                (dx / task.dt * vx.sign() / vx.abs().clamp_min(.05)).clamp(-1., 1.), 0.)
        if task.cfg.experiment.route_tracking:
            heading, offset = route_errors(next_state, task.cfg.terrain.course_v6)
            _, previous_offset = route_errors(state, task.cfg.terrain.course_v6)
            cost = route_lateral_cost(offset)
            terms["cross_track"] = cost / .5
            # 奖励率经 dt 积分后为势差；重新离开中心会返还先前取得的纠偏奖励。
            terms["route_recovery"] = (route_lateral_cost(previous_offset) - cost) / task.dt
            terms["route_heading"] = 1. - heading.cos()
        else:
            terms["cross_track"] = ((physical[:, POSE.start + 1] - state.context[:, CONTEXT_DIM]) / .5).square().clamp_max(1.)
        if task.cfg.terrain.course_v2:
            pitch, roll = physical[:, GRAVITY][:, :2].unbind(-1)
            excess = (pitch.abs() - math.sin(math.radians(15.))).clamp_min(0.)
            terms["body_orientation_l2"] = (roll.square() + excess.square()).clamp_max(1.)
            actor = task.v2_actor
            residual = (action - actor.corrected_base(decision_frame)) / actor.residual_limit
            stairs = _stair_progress(task, state, next_state, origin, terms, velocity, support)
        else:
            residual = (action - task.eth_base(decision_frame)) * (.25 / .10)
        terms["residual_magnitude"] = residual.square().mean(-1)
        foot_v = physical[:, FOOT_VELOCITY_XY].unflatten(-1, (4, 2))
        if task.cfg.terrain.course_v4:
            # 连续踏板的边缘邻域会重叠，不让滑移跟随摆腿代价一起放宽。
            weight = 1. - (1. - cfg.stair_gait_fraction) * stairs
            _gait_terms(state, action, next_state, weight, terms, task.dt, task.cfg.terrain.course_v5)
            speed2 = foot_v.square().sum(-1)
            slip = (1. - (1. - cfg.stair_slip_fraction) * stairs[:, None]) * speed2 / (speed2 + .15**2)
        else:
            slip = (foot_v / .3).square().sum(-1).clamp_max(1.)
        terms["foot_slip"] = (slip * support).sum(-1) / support.sum(-1).clamp_min(1)
    if task.cfg.terrain.tgi and task.cfg.terrain.course_v6:
        forces = next_state.context[:, -39:-27].reshape(-1, 4, 3)
        terms["foot_impact"] = (forces.norm(dim=-1) - 600.).relu().sum(-1) / 100.
    return terms
