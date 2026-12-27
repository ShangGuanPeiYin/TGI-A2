# Copyright (c) 2026-2027 zh
"""只统计每行首个完整回合，按速度组合和训练种子分别验收。"""

from itertools import product

import torch

from ..go2_supermimic.mdp.a2_perception import supporting_feet
from ..go2_supermimic.mdp.reference_state import FEET, FOOT_VELOCITY_XY
from .route import Failure, M, Phase
from .terrain import COURSES, FLIGHTS, TARGET

SPEEDS = tuple(product((.2, .25), (.18, .22)))


def first_step(terminal):
    first = (terminal[:, M.UP] <= 1) & (terminal[:, M.PHASE] <= Phase.UP)
    first |= (terminal[:, M.DOWN] <= 1) & ((terminal[:, M.PHASE] == Phase.RETURN)
                                          | (terminal[:, M.PHASE] == Phase.DOWN))
    return first


class FlatGait:
    """按指令方向分组，仅统计平地行进拍。脚底必须离地至少 1.5 cm 才可计下一次承重。"""

    def __init__(self, rows, dt):
        self.dt = dt
        self.events = torch.zeros(len(rows), 2, 4, device=rows.device)
        self.raised = torch.zeros_like(self.events, dtype=torch.bool)
        self.ticks = torch.zeros_like(self.events[..., 0])
        self.support = torch.zeros_like(self.ticks)
        self.slip = torch.zeros_like(self.ticks)

    def add(self, physical, command, active):
        direction = torch.stack((command > .1, command < -.1), 1) & active[:, None]
        support = supporting_feet(physical)[:, None, :] & direction[..., None]
        z = physical[:, -1:] + physical[:, FEET].reshape(-1, 4, 3)[:, :, 2] - .032
        self.events += self.raised & support
        self.raised = (self.raised | (z >= .015)[:, None]) & ~support & direction[..., None]
        self.ticks += direction
        speed = physical[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2).norm(dim=-1)
        self.slip += (support * speed[:, None, :]).sum(-1)
        self.support += support.sum(-1)

    def passes(self):
        seconds = self.ticks * self.dt
        return ((seconds >= 3.) & (self.events.amin(-1) >= seconds)
                & (self.support > 0) & (self.slip <= .10 * self.support))


@torch.no_grad()
def rollout(env, agent, rows, *, course=None, diagnostics=False):
    env.reset(rows=rows)
    task = env.task
    alive = torch.ones_like(rows, dtype=torch.bool)
    terminal = task.route(env.state).clone()
    worst_yaw = torch.zeros_like(rows, dtype=torch.float32)
    missed = torch.zeros_like(alive)
    if diagnostics:
        initial_x = env.state.physical[:, 70].clone()
        stop_x = torch.zeros_like(initial_x)
        final_x = torch.zeros_like(initial_x)
        entered = torch.zeros(env.n, len(Phase), device=env.device, dtype=torch.bool)
        entered[:, Phase.APPROACH] = True
    if course is not None:
        flat = terminal[:, M.COUNT] == 0
        gait = FlatGait(rows, task.dt)
    for tick in range(1, int(terminal[:, M.LIMIT].max())+1):
        if course is not None:
            vx = env.state.command[:, 0]
            moving = alive & flat & (task.route(env.state)[:, M.PHASE] != Phase.STOP)
        final, _, done = env.step(agent(env.history))
        if course is not None:
            gait.add(final.physical, vx, moving)
        route = task.route(final)
        if task.missed_scan_s is not None and tick == round(task.missed_scan_s/task.dt):
            stamp = final.memory[:, task.map_memory.stop-1]
            missed = alive & (stamp >= 0.) & (stamp < task.missed_scan_s-.001)
        worst_yaw = torch.maximum(worst_yaw, final.physical[:, 72].abs()*alive)
        if diagnostics:
            entered[alive, route[alive, M.PHASE].long()] = True
            stop_x = torch.where(alive & (route[:, M.PHASE] == Phase.STOP), final.physical[:, 70], stop_x)
            final_x = torch.where(alive, final.physical[:, 70], final_x)
        terminal[alive & done] = route[alive & done]
        alive &= ~done
        if not alive.any():
            break
    if alive.any():
        raise RuntimeError("Unfinished route after episode deadline")
    reason = terminal[:, M.FAIL]
    stall = reason == Failure.STALL
    first = first_step(terminal)
    passed = terminal[:, M.PHASE] == Phase.SUCCESS
    group = torch.ones_like(alive) if course is None else torch.isin(rows, course)
    result = dict(episodes=int(group.sum()), success=int((passed & group).sum()),
                  missed_scan_episodes=int(missed[group].sum()), first_stall=int((first & stall & group).sum()),
                  max_yaw=float(worst_yaw[group].max()), up=float(terminal[group, M.UP].mean()),
                  down=float(terminal[group, M.DOWN].mean()),
                  **{code.name.lower(): int(((reason == code) & group).sum()) for code in Failure if code})
    if course is not None:
        hardest = rows == course[-1]
        forward, reverse = gait.passes().unbind(1)
        walked = flat & passed & forward & reverse
        n = int(flat.sum())
        result.update(hardest_success=int((passed & hardest).sum()), hardest_episodes=int(hardest.sum()),
                      flat_episodes=n, flat_success=int((flat & passed).sum()),
                      flat_forward_walk=int((flat & forward).sum()), flat_reverse_walk=int((flat & reverse).sum()),
                      flat_both_walk=int(walked.sum()), gait_ok=n > 0 and int(walked.sum())*5 >= 4*n)
    if diagnostics:
        result["trials"] = dict(
            entered={phase.name: entered[:, phase].tolist() for phase in Phase},
            phase=[Phase(i).name for i in terminal[:, M.PHASE].tolist()],
            up=terminal[:, M.UP].long().tolist(), down=terminal[:, M.DOWN].long().tolist(),
            reason=[Failure(i).name for i in reason.tolist()], forward=terminal[:, M.FORWARD].tolist(),
            reverse=terminal[:, M.REVERSE].tolist(), start_x=initial_x.tolist(), stop_x=stop_x.tolist(),
            end_x=final_x.tolist(), origin=terminal[:, M.ORIGIN].tolist(), time=(terminal[:, M.CLOCK]*task.dt).tolist())
        if course is not None:
            result["trials"].update(
                gait=gait.passes().tolist(), slip=(gait.slip/gait.support.clamp_min(1)).tolist(),
                hz=(gait.events / (task.dt*gait.ticks.clamp_min(1)[..., None])).tolist())
    return result


def gate(env, learner, stage):
    env.task.foothold_predictor.load_state_dict(learner.predictor.state_dict())
    course = torch.tensor([FLIGHTS.index(flight) for flight in COURSES[stage]], device=env.device)
    rows = course[env.ids % len(course)]
    if stage:
        # 平地保留行单独判定，不能抬高当前楼梯档的通过率。
        rows[-min(8, max(1, len(rows)//4)):] = FLIGHTS.index(COURSES[0][0])
    return rollout(env, learner.agent, rows, course=course)


def verdict(records):
    if len(records) != 12 or len({r["algorithm"] for r in records}) != 1:
        raise ValueError("Expected one algorithm and 12 groups")
    seeds = {r["seed"] for r in records}
    if len(seeds) != 3:
        raise ValueError("Three independent training seeds required")
    passed = []
    for speeds in SPEEDS:
        group = [r for r in records if tuple(r["speeds"]) == speeds]
        if len(group) != 3 or {r["seed"] for r in group} != seeds:
            raise ValueError("Missing or duplicated evaluation group")
        if any(r["episodes"] != 64 or r["success"]+sum(r[c.name.lower()] for c in Failure if c) != 64
               for r in group):
            raise ValueError("Invalid episode counts")
        passed.append(min(r["success"] for r in group) >= 59 and sum(r["success"] for r in group) >= 183
                      and sum(r["first_stall"] for r in group) <= 1
                      and sum(r["fall"] for r in group) <= 3)
    return all(passed)


def _checkpoints(paths):
    """同一次三种子验收必须采用相同迁移来源、控制器和训练或离线转换方式。"""
    from .transfer import validate_checkpoint

    seen = set()
    groups = set()
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        validate_checkpoint(data)
        source = data["source"]
        groups.add((data["version"], data.get("evaluation_only", False),
                    data["version"] == 3 and "training" not in data["rollout"],
                    source.get("actor_origin", "v6_tgi_ema"), source["iteration"],
                    source.get("dynamics", {}).get("iteration")))
        if len(groups) != 1 or data["seed"] in seen:
            raise ValueError("Mixed checkpoint origins or repeated training seed")
        seen.add(data["seed"])
        yield path, data


def evaluate(paths, device, condition="clean"):
    from .environment import Environment
    from .transfer import evaluation_actor

    results = []
    if condition not in ("clean", "noisy", "lost_scan", "offset", "low_friction"):
        raise ValueError("Invalid evaluation condition")
    for index, (path, data) in enumerate(_checkpoints(paths)):
        for pair, speeds in enumerate(SPEEDS):
            seed = 912000 + index*100 + pair
            torch.manual_seed(seed)
            env = Environment(64, device, seed, flights=(TARGET,), speeds=speeds, noisy=condition == "noisy", condition=condition)
            try:
                agent = evaluation_actor(data, env.device)
                env.task.foothold_predictor.load_state_dict(data["predictor"])
                torch.manual_seed(seed)
                if condition == "lost_scan":
                    env.task.missed_scan_s = 1.4
                result = rollout(env, agent, torch.zeros_like(env.ids))
                result.update(algorithm=data["algorithm"], seed=data["seed"], speeds=speeds,
                              version=data["version"], evaluation_only=data.get("evaluation_only", False),
                              evaluation_seed=seed, checkpoint=str(path), steps=data["steps"])
                results.append(result)
                print("RESULT", result, flush=True)
            finally:
                env.close()
    tested = condition != "lost_scan" or all(r["missed_scan_episodes"] >= 59 for r in results)
    return dict(condition=condition, results=results, passed=verdict(results) and tested)
