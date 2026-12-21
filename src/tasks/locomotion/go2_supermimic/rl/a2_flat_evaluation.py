# Copyright (c) 2026-2027 zh
"""内容：在固定初态测试平地直行，按实际承重落脚记录步频、步长与打滑。"""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from ..mdp.a2_perception import supporting_feet
from ..mdp.reference_state import FEET, FOOT_CONTACT_FORCE, FOOT_VELOCITY_XY, JOINT_ACCELERATION, JOINT_TORQUE, JOINT_VELOCITY, LEG_CONTACT_FORCE, POSE, yaw_rotate_inverse

SPEEDS = (.3, .5, .6)
SEED = 10037
EPISODES = 64
SECONDS = 12
INTERVAL = 250
FLAT_BUDGET = 3000


@contextmanager
def video_writer(path, fps, width, height):
    if path is None:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
               "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed to encode the flat evaluation")


def absolute_joint_power(physical):
    """各关节执行器机械功率绝对值之和（W），不等同于电池功耗。"""
    return (physical[:, JOINT_TORQUE] * physical[:, JOINT_VELOCITY]).abs().sum(-1)


def _foot_world_xy(state):
    local = state.physical[:, FEET].reshape(-1, 4, 3)
    pose = state.physical[:, POSE]
    return yaw_rotate_inverse(local, -pose[:, 2:3])[..., :2] + pose[:, None, :2]


def episode_passes(progress, peak_lateral, fell, complete, speed):
    return complete & ~fell & (progress >= .8 * speed * SECONDS) & (progress <= 1.2 * speed * SECONDS) & (peak_lateral <= .5)


@torch.inference_mode()
def run_flat_case(env, policy, speed, *, branch, video=None, seed_offset=0, pair=None):
    a = env.adapter
    n = a.num_envs
    steps = round(SECONDS / a.step_dt)
    seed = SEED + seed_offset + SPEEDS.index(speed)
    torch.manual_seed(seed)
    a.set_play_commands((speed, 0., 0.))
    obs = env.reset()
    initial = a.get_state()
    if pair is not None:
        pair.capture(a, initial, obs, branch)
    last_xy = _foot_world_xy(initial)
    # 已经承重的脚没有可观察的落脚时间；第二次新落脚时才计入步长。
    latch = a.task.support_latch(initial)
    recorded = torch.zeros_like(latch)
    events = torch.zeros_like(latch, dtype=torch.long)
    stride_count = torch.zeros_like(events)
    stride_distance = torch.zeros_like(last_xy[..., 0])
    slip_distance = torch.zeros_like(stride_distance)
    support_steps = torch.zeros_like(events)
    alive = torch.ones(n, device=a.device, dtype=torch.bool)
    fell = torch.zeros_like(alive)
    ticks = torch.zeros_like(alive, dtype=torch.long)
    disp = torch.zeros(n, 2, device=a.device)
    peak = disp[:, 0].clone()
    absolute_work = torch.zeros_like(peak)
    origin = initial.physical[:, POSE][:, :2].clone()
    with video_writer(video, 1 / (2 * a.step_dt), 1280, 720) as writer:
        for i in range(steps):
            if writer is not None and i % 2 == 0 and bool(alive[0]):
                writer.write(env.render().tobytes())
            action = policy(obs) if branch == "actor" else policy.eth_action(obs["history"])
            obs, _, terminated, truncated, info = env.step(action)
            state = info["final_state"]
            current_xy = _foot_world_xy(state)
            absolute_work += absolute_joint_power(state.physical) * alive * a.step_dt
            support = supporting_feet(state.physical) & alive[:, None]
            # 承重锁存每次接触最多计一次，抖动的力阈值不会成为虚假步数。
            new_latch = a.task.support_latch(state)
            landed = new_latch & ~latch & alive[:, None]
            stride = landed & recorded
            events += landed
            stride_count += stride
            stride_distance += (current_xy - last_xy).norm(dim=-1) * stride
            slip_distance += state.physical[:, FOOT_VELOCITY_XY].reshape(n, 4, 2).norm(dim=-1) * support * a.step_dt
            support_steps += support
            last_xy = torch.where(landed[..., None], current_xy, last_xy)
            recorded |= landed
            latch = new_latch
            disp = torch.where(alive[:, None], state.physical[:, POSE][:, :2] - origin, disp)
            peak = torch.maximum(peak, disp[:, 1].abs())
            ticks += alive
            fell |= alive & terminated
            alive &= ~(terminated | truncated)
    passed = episode_passes(disp[:, 0], peak, fell, ticks == steps, speed)
    dt = a.step_dt
    return dict(seed=seed, episodes=n, succeeded=int(passed.sum()), success_rate=float(passed.float().mean()),
                fell=int(fell.sum()), mean_progress_m=float(disp[:, 0].mean()),
                mean_peak_lateral_m=float(peak.mean()), mean_duration_s=float(ticks.float().mean() * dt),
                absolute_power_w=float(absolute_work.sum() / (ticks.sum() * dt)),
                frequency_hz=(events.sum(0) / (ticks.sum() * dt)).tolist(),
                stride_length_m=(stride_distance.sum(0) / stride_count.sum(0).clamp_min(1)).tolist(),
                strides=stride_count.sum(0).tolist(), support_samples=support_steps.sum(0).tolist(),
                slip_mps=float(slip_distance.sum() / (support_steps.sum().clamp_min(1) * dt)),
                slip_mps_per_foot=(slip_distance.sum(0) / (support_steps.sum(0).clamp_min(1) * dt)).tolist(),
                trials={"progress_m": disp[:, 0].tolist(), "lateral_m": disp[:, 1].tolist(), "peak_lateral_m": peak.tolist(),
                        "fell": fell.tolist(), "passed": passed.tolist(), "steps": ticks.tolist()})


class PairedStart:
    """基线先保存实际重置状态；候选在第一步动作前必须与之逐元素相符。"""

    def capture(self, adapter, state, obs, branch):
        if adapter.cfg.noise.add_noise:
            raise ValueError("Paired playback requires deterministic observations")
        model = adapter.raw_env.sim.model
        # 求解器的加速度与接触力单列核对。其余物理量（含关节力矩、接触标志）保持严格比较。
        physical = state.physical
        core = torch.cat((physical[:, :JOINT_ACCELERATION.start], physical[:, JOINT_ACCELERATION.stop:FOOT_CONTACT_FORCE.start],
                          physical[:, FOOT_CONTACT_FORCE.stop:LEG_CONTACT_FORCE.start], physical[:, LEG_CONTACT_FORCE.stop:]), dim=1)
        data = adapter.raw_env.sim.data
        fields = {"qpos": data.qpos, "qvel": data.qvel, "ctrl": data.ctrl,
                  "physical": core, "solver_joint_acceleration": physical[:, JOINT_ACCELERATION],
                  "solver_contact_force": torch.cat((physical[:, FOOT_CONTACT_FORCE], physical[:, LEG_CONTACT_FORCE]), dim=-1),
                  "context": state.context, "command": state.command,
                  "memory": state.memory, "history": obs["history"]}
        # 完整覆盖本任务 startup 域随机化实际写入的模型字段，包括三轴摩擦与惯量。
        for name in ("geom_friction", "body_ipos", "body_mass", "body_inertia", "body_iquat",
                     "actuator_gainprm", "actuator_biasprm", "dof_frictionloss", "dof_armature"):
            fields[name] = getattr(model, name)
        fields = {name: value.detach().cpu().clone() for name, value in fields.items()}
        axes = matrix_from_quat(fields["body_iquat"])
        fields["body_inertia_tensor"] = (axes * fields["body_inertia"].unsqueeze(-2)) @ axes.transpose(-1, -2)
        self.verify(fields, branch)

    def verify(self, fields, branch):
        if branch == "eth":
            self.reference = fields
            return
        self.maximum_error = {}
        for name, reference in self.reference.items():
            values = fields[name]
            # GPU 并行求解浮点求和顺序有差异；绝对上限同时限制大数值处的相对余量。
            if name in ("solver_joint_acceleration", "solver_contact_force"):
                torch.testing.assert_close(values, reference, rtol=1.e-5, atol=2.e-4, msg=lambda why: f"{name}: {why}")
                if (values-reference).abs().max() > .004:
                    raise ValueError(f"GPU solver field exceeds the absolute pairing bound: {name}")
            elif name == "body_iquat":
                # 惯量张量随机化之后的特征轴分解在 GPU 上有微小舍入差；物理惯量张量另以 1e-6 校验。
                torch.testing.assert_close(values, reference, rtol=0., atol=1.e-5, msg=lambda why: f"{name}: {why}")
            else:
                torch.testing.assert_close(values, reference, rtol=0., atol=1.e-6, msg=lambda why: f"{name}: {why}")
            self.maximum_error[name] = float((values-reference).abs().max())


def _evaluate_branch(checkpoint, device, branch, speed, seed_offset, pair, video):
    from .playback import make_playback

    startup_seed = seed_offset if pair is not None else None
    env, policy = make_playback("Unitree-A2-SuperMimic-Course", checkpoint_file=checkpoint, device=device,
                                evaluation_seed=startup_seed,
                                num_envs=EPISODES, render_mode="rgb_array" if video else None,
                                video_height=720 if video else None, video_width=1280 if video else None)
    try:
        if branch == "eth" and not hasattr(policy, "eth_action"):
            raise ValueError("The requested checkpoint does not include a frozen ETH actor")
        a = env.adapter
        a.raw_env.cfg.auto_reset = False
        a.terrain_curriculum.set_flat_specialist(True)
        a.terrain_curriculum.set_route(0, 0)
        case = run_flat_case(env, policy, speed, branch=branch, video=video, seed_offset=seed_offset, pair=pair)
        print(f"[FLAT] {branch} vx={speed}, {case['succeeded']}/{case['episodes']} passed, "
              f"falls={case['fell']}, mean progress={case['mean_progress_m']:.3f}m, "
              f"mean peak lateral={case['mean_peak_lateral_m']:.3f}m", flush=True)
        return case
    finally:
        env.close()


def launch_gate(report, baseline):
    cases, reference = report["cases"], baseline["cases"]
    walk, eth = cases["0.5"], reference["0.5"]
    return {
        "all_speeds_at_least_eth_successes": all(cases[str(v)]["succeeded"] >= reference[str(v)]["succeeded"] for v in SPEEDS),
        "no_additional_falls": all(cases[str(v)]["fell"] <= reference[str(v)]["fell"] for v in SPEEDS),
        "four_more_successes_at_0.5": walk["succeeded"] >= eth["succeeded"] + 4,
        "ten_percent_less_peak_drift_at_0.5": walk["mean_peak_lateral_m"] <= .90 * eth["mean_peak_lateral_m"],
        "gait": _gait_passes(walk, eth),
    }


def evaluate_checkpoint(checkpoint, *, device, branch, output, video=None, seed_offset=0):
    paired = branch == "paired"
    evaluated = ("eth", "actor") if paired else (branch,)
    reports = {key: {"checkpoint": str(Path(checkpoint).resolve()), "branch": key, "feet": ["FL", "FR", "RL", "RR"],
                     "seconds": SECONDS, "cases": {}} for key in evaluated}
    verified = {}
    for speed in SPEEDS:
        # 各速度和分支均新建场景，防止前一速度的传感器缓存、接触与局部重置污染本次初态。
        pair = PairedStart() if paired else None
        for key in evaluated:
            record = video if speed == .5 and (not paired or key == "actor") else None
            reports[key]["cases"][str(speed)] = _evaluate_branch(checkpoint, device, key, speed, seed_offset, pair, record)
        if paired:
            verified[str(speed)] = {"environments": EPISODES, "startup_seed": seed_offset,
                                    "reset_seed": SEED + seed_offset + SPEEDS.index(speed),
                                    "max_starting_errors": pair.maximum_error}
    if paired:
        checks = launch_gate(reports["actor"], reports["eth"])
        gait = checks.pop("gait")
        report = {**reports, "pairing": verified, "gait_diagnostic_pass": gait,
                  "launch_gate": {"passed": all(checks.values()), "checks": checks},
                  "stair_gate_pass": passing_report(reports["actor"], reports["eth"])}
    else:
        report = reports[branch]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)
    return report


def passing_report(report, baseline):
    """步频与滑移随配对报告记录，专项晋级只看各速度的真实完成率。"""
    return all(report["cases"][str(v)]["success_rate"] >= .90 for v in SPEEDS)


def _gait_passes(walk, eth):
    return (min(walk["strides"] + eth["strides"] + walk["support_samples"] + eth["support_samples"]) > 0
            and walk["slip_mps"] <= eth["slip_mps"]
            and all(f <= 1.2 * ref for f, ref in zip(walk["frequency_hz"], eth["frequency_hz"], strict=True)))


def v4_gait_passes(report):
    """V4 混合课加大连续楼梯采样前，三档均须走完且巡航步态达标。"""
    walk = report["actor"]["cases"]["0.5"]
    return (report["stair_gate_pass"] and min(walk["strides"] + walk["support_samples"]) > 0
            and walk["slip_mps"] <= .05
            and all(2. <= hz <= 3. for hz in walk["frequency_hz"])
            and all(.17 <= stride <= .25 for stride in walk["stride_length_m"]))


def v5_gait_passes(report):
    """保留原有通过率、跨距和滑移门槛，并检查三档跌倒与巡航功率。"""
    cases = report["actor"]["cases"]
    walk = cases["0.5"]
    return (v4_gait_passes(report) and all(cases[str(v)]["fell"] == 0 for v in SPEEDS)
            and max(walk["frequency_hz"]) <= 2.8 and walk["absolute_power_w"] <= 95.)
