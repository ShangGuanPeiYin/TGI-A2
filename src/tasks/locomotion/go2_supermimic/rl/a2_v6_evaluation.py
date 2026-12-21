# Copyright (c) 2026-2027 zh
"""固定批量分组评估 V6 首回合。按方向、路线和速度单列，不用重置后的轨迹补齐。"""

import json
from pathlib import Path

import torch

from ..mdp import a2_course
from ..mdp.a2_perception import SCAN_PERIOD, supporting_feet
from ..mdp.a2_trot_quality import FLAT_SHANK_DZ, TrotQuality, _transfer, episode_posture, front_posture_pass
from ..mdp.a2_course_terrain import V6_RISES
from ..mdp.a2_v6 import SPEEDS, trot_speeds
from ..mdp.reference_state import FOOT_VELOCITY_XY, LEG_CONTACT_FORCE, VELOCITY_HEADING
from ..mdp.state_spec import CONTEXT_ORIGIN
from .a2_flat_evaluation import _foot_world_xy
from .playback import make_playback

# 对齐 V5 对照，在第 14 次更新时漏扫，保留上次有效点云和时间戳。
MISSED_SCAN_S = 14 * SCAN_PERIOD


def cases(mode, targets, *, trot=False):
    def speeds(i, level):
        return trot_speeds(V6_RISES[level], i == 1) if trot else SPEEDS[i]

    if mode == "long40":
        return [(3, 13, -.30), (2, 13, .25), (3, 13, -.20)]
    if mode in ("gate", "noisy", "lost_scan"):
        return [(i + 2, level, speed) for i, level in enumerate(targets) for speed in speeds(i, level)]
    if mode == "down40":
        return [(3, 13, -.3)]
    main = [(i + 2, level, speed) for level in (14, 17) for i in range(2) for speed in speeds(i, level)]
    if mode in ("final", "reference"):
        # 两个策略使用完全相同的首批路线。40 级与粗糙地单列验收。
        return main + [(1, 17, .5), (2, 13, .25 if trot else .5), (3, 13, -.2 if trot else -.3)]
    return [(0, 0, -.2), (0, 0, -.3), (1, 17, .5), (3, 4, -.2), (3, 4, -.3),
            (2, 9, .3), (3, 9, -.2), (2, 15, .3), (3, 15, -.2)] + main


@torch.no_grad()
def evaluate(checkpoint, mode, targets, seed, device, output):
    routes = cases(mode, targets)
    n = {"baseline": 16, "gate": 32, "final": 64, "reference": 64, "down40": 64, "long40": 64, "noisy": 32, "lost_scan": 32}[mode]
    size = n * len(routes)
    env, policy = make_playback("Unitree-A2-SuperMimic-Course", checkpoint_file=checkpoint,
                                num_envs=size, device=device, evaluation_seed=seed)
    try:
        a = env.adapter
        c = a.terrain_curriculum
        if not c.v6:
            raise ValueError("Use the V6 snapshot for the frozen policy")
        if mode == "reference":
            from .deployment import checkpoint_actor, predictor_weights
            checkpoint = a.cfg.terrain.v6_reference
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            actor = checkpoint_actor(saved)[0].to(device)
            a.task.foothold_predictor.load_state_dict(predictor_weights(saved))
            a.task.v2_actor = actor
            a.task.eth_base = actor.eth_base

            def policy(observations):
                return actor(observations["history"])

        trot = c.schedule.trot
        routes = cases(mode, targets, trot=trot)
        # 粗糙地取当前地图最高行，楼梯仍按原路线编号评估。
        routes = [(f, c.map.rows - 1 if f == 1 else row, vx) for f, row, vx in routes]
        width = len(routes)
        full = mode == "final" and c.map.rows == 25
        if full:
            routes = _full_routes(routes)
        single = mode if mode in ("noisy", "lost_scan") else "clean"
        conditions = ("clean", "noisy", "lost_scan") if full else (single,)
        reports = {}
        for condition in conditions:
            a.cfg.noise.add_noise = a.task.cfg.noise.add_noise = condition == "noisy"
            a.task.missed_scan_s = MISSED_SCAN_S if condition == "lost_scan" else None
            results = []
            for start in range(0, len(routes), width):
                # 同一路线在三种观测条件下复用环境编号、域随机化和起点种子。
                results.extend(_rollout(env, policy, routes[start:start + width], width, n,
                                        seed + start, device, condition))
            reports[condition] = results
        report = reports[conditions[0]]
        payload = dict(checkpoint=str(checkpoint), seed=seed, mode=mode, results=report)
        if mode == "gate":
            payload["counts"] = [[report[i+j]["controlled"] for j in range(2)] for i in (0, 2)]
        if mode == "final":
            payload.update(_verdict(reports, trot))
            if full:
                payload["robustness"] = {k: reports[k] for k in ("noisy", "lost_scan")}
        Path(output).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


def _full_routes(original):
    # 保留原终验首批顺序和额外 22 cm，低阶及其他 20 cm 布局按双向两档补齐。
    extra = [(direction + 2, level, speed)
             for level, rise in enumerate(V6_RISES) if .04 <= rise <= .20
             for direction in range(2) for speed in trot_speeds(rise, direction == 1)]
    return original + [route for route in extra if route not in original]


def _verdict(reports, trot):
    def passed(r):
        return (r["controlled"] >= 58 and r["fall"] <= 3
                and (not trot or r["family"] < 2 or r["trot_pass"] >= 58)
                and (r["family"] != 2 or (r["front_posture_passed"] and r["clean_controlled"] >= 58))
                and (r["condition"] != "lost_scan" or r["missed_scan_episodes"] >= 58))

    clean = reports["clean"]
    conditions = {name: all(map(passed, rows)) for name, rows in reports.items()}
    return dict(stairs_passed=all(passed(r) for r in clean if r["family"] >= 2 and r["row"] != 13),
                rough_and_40_passed=all(passed(r) for r in clean if r["family"] == 1 or r["row"] == 13),
                condition_passed=conditions, passed=all(conditions.values()))


def _rollout(env, policy, routes, batch_size, n, seed, device, condition):
    a = env.adapter
    c = a.terrain_curriculum
    trot = c.schedule.trot
    # 最后一批填充未使用的环境，汇总只遍历真实路线。
    padded = routes + [routes[-1]] * (batch_size - len(routes))
    rows = torch.tensor(padded, device=device).repeat_interleave(n, 0)
    size = len(rows)
    family, level, speed = rows.unbind(1)
    c.set_route(family.long(), level.long())
    c.reverse.copy_(speed < 0)
    a.set_play_commands(torch.stack((speed, speed * 0, speed * 0), 1))
    torch.manual_seed(seed)
    obs = env.reset()
    initial = a.get_state()
    assert torch.equal(a.task.yaw(initial).cos() < 0, c.reverse)
    torch.testing.assert_close(initial.command[:, 0], speed)
    start = a.task.world_position(initial)[:, 0]
    exit_x = c.segments[0, level.long(), -1, 0]
    length = torch.where(family >= 2, exit_x + .55, 2.2)
    has_up = any(f == 2 for f, _, _ in routes)
    first_x = c.segments[0, level.long(), 1, 0]
    leg_contact = torch.zeros_like(speed, dtype=torch.bool)
    if trot:
        gait = TrotQuality(speed)
    if has_up:
        samples = torch.zeros(size, 2, dtype=torch.long, device=device)
        flat = torch.zeros_like(samples)
        dz_sum = speed.new_zeros((size, 2))
    limits = torch.ceil(length * 1.5 / speed.abs()) / a.step_dt
    if c.map.rows == 25:
        # 播放移除了原生超时，不能让慢速长梯比训练多获得数秒。
        limits.clamp_max_(round(a.cfg.env.episode_length_s / a.step_dt))
    alive = torch.ones_like(speed, dtype=torch.bool)
    ok, strict, fall, stalled, wrong = [torch.zeros_like(alive) for _ in range(5)]
    ticks, dx, peak, drop, slip, contacts, angle, coverage = [torch.zeros_like(speed) for _ in range(8)]
    error = torch.zeros_like(speed)
    latch = a.task.support_latch(initial)
    landings = torch.zeros_like(latch, dtype=torch.long)
    reasons = torch.zeros_like(c.failure_reasons)
    first_missing = torch.zeros_like(level, dtype=torch.long)
    tested = torch.zeros_like(alive)
    for step in range(1, int(limits.max().ceil()) + 1):
        expected_step = c.route_segment.clone()
        # 使用作出该拍动作时的雷达输入，终止拍也有对应观测，避免混入自动重置。
        coverage += obs["observation"][:, -51:-1].mean(1) * alive
        obs, _, term, trunc, info = env.step(policy(obs))
        state = info["final_state"]
        if condition == "lost_scan" and step == round(MISSED_SCAN_S / a.step_dt):
            stamp = state.memory[:, a.task.map_memory.stop - 1]
            tested = alive & (stamp >= 0.) & (stamp < MISSED_SCAN_S - .001)
        # 首回合终态仍计入，重置后的承重和失败标记不再累计。
        current = a.task.support_latch(state)
        if trot:
            # 仅在梯段计时，以实际承重识别对角交接，排除平地助跑和终点站立。
            local_x = a.task.world_position(state)[:, 0] - state.context[:, CONTEXT_ORIGIN.start]
            active = alive & (family >= 2) & (local_x >= first_x - .3) & (local_x < exit_x)
            gait.add(active, supporting_feet(state.physical), current & ~latch, a.step_dt)
        landings += current & ~latch & alive[:, None]
        latch = current
        reasons |= c.failure_reasons & (alive & term)
        ticks += alive
        ok |= alive & a.last_course_success
        strict |= alive & c.last_strict_success
        fall |= alive & term
        stalled |= alive & c.last_stalled
        dx = torch.where(alive, a.task.world_position(state)[:, 0] - start, dx)
        facing = a.task.yaw(state).cos() * speed.sign()
        wrong |= alive & (facing <= 0.)
        angle = torch.maximum(angle, facing.clamp(-1., 1.).acos() * alive)
        velocity = state.physical[:, VELOCITY_HEADING]
        longitudinal = velocity[:, 0] * a.task.yaw(state).cos() - velocity[:, 1] * a.task.yaw(state).sin()
        error += (velocity[:, 0] - speed).square() * alive
        peak = torch.maximum(peak, longitudinal.abs() * alive)
        drop = torch.maximum(drop, -velocity[:, 2] * alive)
        support = supporting_feet(state.physical) & alive[:, None]
        # 含终止拍的非足碰撞，按传感器历史定义判定。
        leg_contact |= alive & (state.physical[:, LEG_CONTACT_FORCE].squeeze(-1) >= 1.)
        if has_up:
            # 用各足沿世界 x 轴的位置排除前后平台，保留有符号高度差以识别反翘。
            x = _foot_world_xy(state)[:, :2, 0] - state.context[:, CONTEXT_ORIGIN.start, None]
            loaded = support[:, :2] & (family == 2)[:, None] & (x >= first_x[:, None]) & (x < exit_x[:, None])
            dz = a2_course.front_shank_dz(state.physical)
            samples += loaded
            flat += loaded & (dz < FLAT_SHANK_DZ)
            dz_sum += torch.where(loaded, dz, 0.)
        slip += (state.physical[:, FOOT_VELOCITY_XY].reshape(size, 4, 2).norm(dim=-1) * support).sum(1)
        contacts += support.sum(1)
        ended = term | trunc | (ticks >= limits)
        first_missing = torch.where(alive & ended, expected_step, first_missing)
        alive &= ~ended
        if not alive.any():
            break
    controlled = ok & (strict | (family < 2)) & ~wrong & ~fall & (peak <= 1.) & (drop <= 1.)
    if trot:
        q = gait.summary(c.rises[level.long()], family == 3, dx, ticks, speed, a.step_dt, paced=c.map.rows == 25)
        trot_pass = controlled & q.coordinated & ~leg_contact
        if has_up and c.map.rows == 25:
            # 单回合与 SGS 一致，组级姿态门槛仍在后面单独检查。
            trot_pass &= (family != 2) | episode_posture(samples, flat, dz_sum)
    report = []
    for i, (f, row, vx) in enumerate(routes):
        s = slice(i*n, (i+1)*n)
        flags = dict(success=ok, strict=strict, controlled=controlled, fall=fall, stalled=stalled, wrong=wrong)
        result = {key: int(value[s].sum()) for key, value in flags.items()}
        if trot and f >= 2:
            valid = gait.switches[s] >= 2
            observed = valid.sum().clamp_min(1)
            result.update(interval_episodes=int(valid.sum()), stair_hz_by_foot=q.stair_hz[s].mean(0).tolist(),
                          max_foot_hz_p95=float(q.hz_max[s].quantile(.95)), hz_spread_p95=float(q.spread[s].quantile(.95)),
                          over_hz=int((q.hz_max[s] > q.max_hz[s]).sum()), spread_over_half=int((q.spread[s] > .5).sum()),
                          switch_interval_s=float((q.mean_interval[s] * valid).sum() / observed),
                          switch_cv=float((q.interval_cv[s] * valid).sum() / observed),
                          overlap_40ms_rate=float(gait.safe_switch[s].sum() / gait.switches[s].sum().clamp_min(1.)))
            result.update(trot_pass=int(trot_pass[s].sum()), leg_contact_episodes=int(leg_contact[s].sum()),
                          diagonal_rate=float(q.diagonal[s].mean()), under_two_rate=float((gait.under_two[s]/q.frames[s]).mean()),
                          four_rate=float((gait.four[s]/q.frames[s]).mean()), pair_switches=float(gait.switches[s].mean()),
                          stair_min_hz=float(q.stair_hz[s].mean(0).min()), stair_max_hz=float(q.stair_hz[s].mean(0).max()))
        if f == 2:
            count = samples[s].sum(0)
            mean = dz_sum[s].sum(0) / count.clamp_min(1)
            rate = flat[s].sum(0) / count.clamp_min(1)
            result.update(leg_contact_episodes=int(leg_contact[s].sum()),
                          clean_controlled=int((controlled[s] & ~leg_contact[s]).sum()),
                          front_support_samples=count.tolist(), front_shank_mean_dz_m=mean.tolist(),
                          front_shank_flat_rate=rate.tolist(),
                          front_posture_passed=bool(front_posture_pass(count, rate, mean)))
        # 以各组有效环境秒为分母，依 FL、FR、RL、RR 顺序计算各足频率。
        hz = (landings[s].sum(0) / (ticks[s].sum() * a.step_dt)).tolist()
        tilt, clearance, lane = reasons[:, s].sum(1).tolist()
        result.update(foot_frequency_hz=hz, min_hz=min(hz), max_hz=max(hz),
                      mean_peak_descent_mps=float(drop[s].mean()),
                      peak_drop_over_1mps_rate=float((drop[s] > 1.).float().mean()),
                      tilt_failures=tilt, clearance_failures=clearance, lane_failures=lane)
        result.update(family=f, row=row, speed=vx, episodes=n, rise=c.heights[row] if f >= 2 else 0.,
                      duration=float(ticks[s].mean() * a.step_dt), mean_route_vx=float((dx[s]/ticks[s]).mean()/a.step_dt),
                      speed_rmse=float((error[s].sum()/ticks[s].sum()).sqrt()),
                      first_unconfirmed_segment=first_missing[s][~strict[s]].tolist() if f >= 2 else [],
                      peak_vx=float(peak[s].max()), peak_drop=float(drop[s].max()),
                      max_yaw_error_rad=float(angle[s].max()), slip=float(slip[s].sum()/contacts[s].sum().clamp_min(1)),
                      rear_coverage=float(coverage[s].sum()/ticks[s].sum()))
        if condition == "lost_scan":
            result["missed_scan_episodes"] = int(tested[s].sum())
        result.update(condition=condition, seed=seed)
        print("RESULT", result, flush=True)
        report.append(result)
    return report
