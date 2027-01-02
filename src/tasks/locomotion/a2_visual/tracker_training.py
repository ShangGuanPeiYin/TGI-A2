# Copyright (c) 2026-2027 zh
"""运动跟踪器离线克隆、闭环纠偏、独立留出评估与原子断点。"""

import argparse
from copy import deepcopy
import os
import json
from pathlib import Path
import time

import torch

from .tracker import MotionTracker, ResponseHead, imitation_step, labels, measure, mixed_order
from .tracker_course import STRIDE, CollectionPlan, TrackerCourse, Visits, eligible_groups, passed, rank, rollout


FORMAT = "a2_motion_tracker_windows_v2"
VALIDATE_SECONDS = 600.


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def _atomic(path, value):
    temporary = path.with_suffix(".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def _load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError("Not a motion tracker checkpoint")
    return saved


def _dataset(args):
    from .tracker_data import TrackerData

    data = TrackerData.load(args.data, args.device)
    if not data.has_windows:
        raise ValueError("Measured PD responses and actuator snapshots required")
    stat = args.data.stat()
    identity = dict(path=str(args.data.resolve()), bytes=stat.st_size, modified=stat.st_mtime_ns,
                    frames=len(data.clip), valid=int(data.valid.sum()), clips=data.bank.lengths.tolist())
    return data, identity


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Session:
    """显式保存每个训练阶段内的轮次和下个样本偏移；洗牌由种子、阶段和轮次唯一确定。"""

    def __init__(self, data, identity, args, seed, path):
        self.data, self.args, self.path = data, args, path
        self.seed, self.device = seed, torch.device(args.device)
        self.signature = dict(data=identity, seed=seed, device=args.device, batch_size=args.batch_size,
                              lr=args.lr, epochs=args.epochs, rounds=args.rounds, round_epochs=args.round_epochs,
                              labels_per_round=args.labels_per_round, num_envs=args.num_envs, smoke=args.smoke,
                              validation=args.validate, sampling="event_windows",
                              solver=os.environ.get("A2_MPC_PYTHON") if args.mpc else None,
                              mpc=str(args.mpc.resolve()) if args.mpc is not None else None)
        self.course = TrackerCourse(eligible_groups(data))
        torch.manual_seed(seed)
        self.policy = MotionTracker().to(self.device)
        self.auxiliary = ResponseHead().to(self.device)
        self.optimizer = torch.optim.Adam([*self.policy.parameters(), *self.auxiliary.parameters()], lr=args.lr)
        self.optimizer_steps = 0
        self.best = None
        self.corrections = []
        self.stage = self.epoch = self.cursor = self.step = 0
        self.seconds = 0.
        self.collected = False
        self.trained = []
        self.sums = torch.zeros(8, device=self.device)
        self.peak = torch.zeros((), device=self.device)

    def record(self, event, **fields):
        row = dict(event=event, stage=self.stage, epoch=self.epoch, update=self.step,
                   update_seconds=self.seconds, seed=self.seed, **fields)
        line = json.dumps(row, allow_nan=False)
        with (self.path/"metrics.jsonl").open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    def save(self):
        state = dict(format=FORMAT, signature=self.signature, policy=self.policy.state_dict(),
                     stage=self.stage, step=self.step, groups=self.trained,
                     selected_step=None if self.best is None else self.best["step"])
        _atomic(self.path/f"model_{self.step}.pt", state)
        state.update(optimizer=self.optimizer.state_dict(), epoch=self.epoch, cursor=self.cursor,
                     auxiliary=self.auxiliary.state_dict(), optimizer_steps=self.optimizer_steps, best=self.best,
                     gaps=self.course.gaps,
                     seconds=self.seconds, sums=self.sums, peak=self.peak, corrections=self.corrections,
                     levels=self.course.levels, mastered=self.course.mastered, collected=self.collected)
        _atomic(self.path/"latest.pt", state)

    def resume(self, path):
        saved = _load(path)
        if saved["signature"] != self.signature or "optimizer" not in saved:
            raise ValueError("Expected a full checkpoint with identical data and training configuration")
        self.policy.load_state_dict(saved["policy"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.auxiliary.load_state_dict(saved["auxiliary"])
        self.optimizer_steps, self.best = saved["optimizer_steps"], saved["best"]
        self.course.gaps = saved["gaps"]
        self.course.levels, self.course.mastered = saved["levels"], saved["mastered"]
        self.trained = saved["groups"]
        for key in ("stage", "epoch", "cursor", "step", "seconds", "corrections", "collected"):
            setattr(self, key, saved[key])
        self.sums.copy_(saved["sums"])
        self.peak.copy_(saved["peak"])

    def training_set(self, groups):
        original = labels(self.data, 0, groups)
        added = [r for r in self.corrections if (r["course"], r["level"]) in groups]
        if not added:
            return original
        fields = ("history", "reference", "action", "aux", "aux_valid", "stratum")
        return tuple(torch.cat([x, *(row[k].to(self.device) for row in added)])
                     for x, k in zip(original, fields, strict=True))

    def fit(self, groups):
        args = self.args
        dataset = self.training_set(groups)
        verified = sum(len(r["action"]) for r in self.corrections if (r["course"], r["level"]) in groups)
        nominal = len(dataset[0])-verified
        strata = dataset[-1].cpu()
        self.trained = sorted(set(self.trained).union(groups))
        self.policy.train()
        while self.epoch < (args.round_epochs if self.stage else args.epochs):
            key = self.seed + self.stage*1_000_000 + self.epoch
            order, corrected_count = mixed_order(strata, nominal, key, clone_only=not self.stage)
            counts = torch.bincount(strata[order], minlength=4*STRIDE).tolist()
            corrected = torch.bincount(strata[order[order >= nominal]], minlength=4*STRIDE).tolist()
            order, n = order.to(self.device), len(order)
            while self.cursor < n:
                indices = order[self.cursor:self.cursor+args.batch_size]
                batch = tuple(x.index_select(0, indices) for x in dataset[:-1])
                _sync(self.device)
                begin = time.monotonic()
                terms = imitation_step(self.policy, self.auxiliary, self.optimizer, batch, indices >= nominal)
                _sync(self.device)
                elapsed = time.monotonic()-begin
                if self.step:
                    self.seconds += elapsed
                self.step += 1
                self.optimizer_steps += 1
                self.cursor += len(indices)
                self.sums[:2] += len(indices)*terms[:2]
                self.sums[2:7] += terms[2:7]
                self.sums[7] += len(indices)*terms[7]
                self.peak = torch.maximum(self.peak, terms[1])
                if self.step % args.save_interval == 0:
                    self.save()
            self.epoch += 1
            loss, mean_grad = (self.sums[:2]/n).tolist()
            source_loss, target_loss, motion, support, valid, total = self.sums[2:].tolist()
            self.record("fit", labels=n, nominal=n-corrected_count, unique_nominal=nominal,
                        verified=verified, corrected=corrected_count, response_frames=int(valid),
                        motion_huber=motion/valid, support_bce=support/valid, objective=total/n,
                        event_counts=counts, corrected_events=corrected,
                        nominal_huber=source_loss/(n-corrected_count),
                        corrected_huber=target_loss/corrected_count if corrected_count else None,
                        train_huber=loss, grad_norm=mean_grad, peak_grad=float(self.peak))
            self.cursor = 0
            self.sums.zero_()
            self.peak.zero_()
        if not all(p.isfinite().all() for p in (*self.policy.parameters(), *self.auxiliary.parameters())):
            raise FloatingPointError("Nonfinite tracker weights")
        self.policy.eval()
        self.record("validation_labels", groups=groups, **measure(
            self.policy, labels(self.data, 1, groups), args.batch_size))

    def collect(self, sim, relabel):
        from ..a2_stairs.route import Failure

        seed = self.seed+100_000+self.stage
        plan = CollectionPlan(self.data, self.course, self.args.num_envs, self.args.labels_per_round, seed)
        visits = Visits(self.data, plan, seed)
        report = sim.collect(self.policy.eval(), data=self.data, clip_id=plan.clip, start_tick=plan.start,
                             seed=seed, observer=visits)
        added, stats = visits.validated(relabel, self.corrections)
        plan.feedback(self.data, report, visits, stats)
        self.corrections.extend(added)
        for c, level in plan.groups:
            rows = {code % STRIDE: v for code, v in stats.items() if code//STRIDE == c}
            failure = report["failure"][plan.target//STRIDE == c]
            self.record("relabel", course=c, level=level, events=rows,
                        failures={f.name: int((failure == f).sum()) for f in Failure if f != Failure.NONE},
                        policy_steps=sum(row["policy_steps"] for row in rows.values()),
                        tried=sum(row["tried"] for row in rows.values()),
                        accepted=sum(row["accepted"] for row in rows.values()))
        self.collected = True
        self.record("aggregation", physical_slots=len(plan.clip), physical_steps=report["active_steps"],
                    new_labels=sum(len(r["action"]) for r in added),
                    replanned=sum(row["replanned"] for row in stats.values()),
                    replan_accepted=sum(row["replan"] for row in stats.values()),
                    unused_replans=sum(row["unused_replans"] for row in stats.values()),
                    verified=sum(len(r["action"]) for r in self.corrections))
        self.save()

    def _validation(self, sim, policy, group):
        c, level = group
        # 固定每组独立验证初态。训练采集和最终留出的种子、路线均与此处隔离。
        seed = self.seed+200_000+c*100+level
        return rollout(sim, policy, self.data, group, 1, self.args.num_envs, seed)[0]

    def select(self, sim):
        groups = self.course.groups()
        checks = self.course.checks()
        reports = [self._validation(sim, self.policy, group) for group in checks]
        baseline = []
        if self.best is not None:
            known = {(r["course"], r["level"]): r for r in self.best["reports"]}
            missing = [g for g in checks if g not in known]
            if missing:
                # 新开放的任务也要在相同起点运行旧权重，避免只比较不同档位的成功率。
                incumbent = MotionTracker().to(self.device)
                incumbent.load_state_dict(self.best["policy"])
                for group in missing:
                    known[group] = self._validation(sim, incumbent, group)
            baseline = [known[g] for g in checks]
        lost = [r for old, r in zip(baseline, reports) if passed(old) and not passed(r)]
        rollback = bool(baseline and (lost or rank(reports) < rank(baseline)))
        if rollback:
            self.policy.load_state_dict(self.best["policy"])
            self.auxiliary.load_state_dict(self.best["auxiliary"])
            self.optimizer.load_state_dict(deepcopy(self.best["optimizer"]))
            self.optimizer_steps = self.best["optimizer_steps"]
            self.best["reports"] = baseline
            self.course.retreat(reports)
        else:
            self.best = deepcopy(dict(policy=self.policy.state_dict(), auxiliary=self.auxiliary.state_dict(),
                                      optimizer=self.optimizer.state_dict(), optimizer_steps=self.optimizer_steps,
                                      step=self.step, reports=reports))
            self.course.update(reports[:len(groups)])
            self.course.retreat(reports[len(groups):])
        self.record("validation_gate", reports=reports, retained=self.best["reports"], rollback=rollback,
                    selected_step=self.best["step"], optimizer_steps=self.optimizer_steps,
                    next_groups=self.course.groups(), mastered=self.course.mastered,
                    missing_data=self.course.unavailable())

    def closed_loop(self, sim, relabel):
        if self.stage > self.args.rounds:
            # 所有门控已完成，断点可能恰好位于终验前。只在新目录保存原训练状态并重新终验。
            self.save()
            self.record("resume_final_evaluation", groups=self.trained)
        while self.stage <= self.args.rounds:
            groups = self.course.groups()
            if self.stage and not self.collected:
                self.collect(sim, relabel)
            self.fit(groups)
            self.select(sim)
            self.stage += 1
            self.epoch = 0
            self.collected = False
            self.save()
        # 冒烟和调试只能使用验证集，最终独立测试轨迹仅在正式训练结束后进入推理。
        split = 1 if self.args.smoke else 2
        event = "smoke_validation" if self.args.smoke else "held_out_test"
        results = [rollout(sim, self.policy, self.data, g, split, self.args.num_envs,
                           self.seed+300_000+j)[0] for j, g in enumerate(self.trained)]
        self.record(event, reports=results, groups=self.trained, selected_step=self.best["step"],
                    **measure(self.policy, labels(self.data, split, self.trained), self.args.batch_size))
        _write(self.path/"result.json", dict(event=event, reports=results, updates=self.step,
                                             selected_step=self.best["step"], update_seconds=self.seconds,
                                             missing_data=self.course.unavailable()))

    def verify(self):
        # 用全新模型和优化器恢复，核对末次更新、聚合数据、预测与 Adam 步数。
        restored = Session(self.data, self.signature["data"], self.args, self.seed, self.path)
        restored.resume(self.path/"latest.pt")
        sample = labels(self.data, 1, self.trained[:1])
        inputs = tuple(x[:8] for x in sample[:2])
        with torch.no_grad():
            if (not self.step or restored.step != self.step or restored.stage != self.stage
                    or len(restored.corrections) != len(self.corrections)
                    or not torch.equal(restored.policy(*inputs), self.policy(*inputs))
                    or not restored.optimizer.state
                    or any(not torch.equal(a, b) for a, b in zip(restored.auxiliary.parameters(),
                                                                 self.auxiliary.parameters(), strict=True))
                    or any(int(v["step"]) != self.optimizer_steps for v in restored.optimizer.state.values())):
                raise RuntimeError("Training checkpoint did not restore the updated tracker")


def _options():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seed", type=int, default=623001)
    parser.add_argument("--num-envs", type=int, default=4096)
    return parser


def _write_options(args):
    args.output.mkdir(parents=True, exist_ok=False)
    _write(args.output/"options.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})


def _validate(data, identity, args):
    """按独立种子验证完整平地 BC，未访问测试集，不复用任何一个种子的权重。"""
    elapsed = 0.
    seeds = []
    for i in range(args.max_validation_seeds):
        seed = args.seed+i
        path = args.output/f"seed_{seed}"
        path.mkdir()
        run = Session(data, identity, args, seed, path)
        groups = run.course.groups()
        sample = labels(data, 1, groups)
        before = measure(run.policy, sample, args.batch_size)
        run.record("initial_labels", **before)
        run.fit(groups)
        run.save()
        run.verify()
        after = measure(run.policy, sample, args.batch_size)
        if not after["huber"] < before["huber"]:
            raise RuntimeError("Held-out loss did not improve during BC validation")
        elapsed += run.seconds
        seeds.append(dict(seed=seed, initial=before, final=after, updates=run.step, update_seconds=run.seconds))
        complete = elapsed >= VALIDATE_SECONDS and len(seeds) >= 2
        _write(args.output/"validation.json", dict(seeds=seeds, update_seconds=elapsed, complete=complete))
        if complete:
            return
    raise RuntimeError("Validation seed budget exhausted before 600 seconds of optimization")


def train_main(argv):
    parser = _options()
    parser.add_argument("--mpc", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--lr", default=.0003, type=float)
    parser.add_argument("--epochs", default=150, type=int)
    parser.add_argument("--rounds", default=20, type=int)
    parser.add_argument("--round-epochs", default=10, type=int)
    parser.add_argument("--labels-per-round", default=2048, type=int)
    parser.add_argument("--save-interval", default=250, type=int)
    parser.add_argument("--max-validation-seeds", default=64, type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if (min(args.batch_size, args.epochs, args.round_epochs, args.save_interval,
            args.max_validation_seeds, args.num_envs) < 1 or args.rounds < 0
            or args.labels_per_round < 4 or not 0 < args.lr < 1):
        parser.error("Invalid training budget")
    if args.validate:
        if args.device != "cpu" or args.resume or args.max_validation_seeds < 2:
            parser.error("Independent validation requires CPU and fresh seeds")
        torch.set_num_threads(1)
    elif args.rounds and not args.mpc:
        parser.error("Closed-loop corrections require --mpc")
    if not args.smoke and not args.validate and args.num_envs != 4096:
        parser.error("Use --smoke for a smaller physical pool")
    _write_options(args)
    data, identity = _dataset(args)
    print("START", json.dumps(identity), "seed", args.seed, flush=True)
    if args.validate:
        _validate(data, identity, args)
        print("PASS independent BC validation", flush=True)
        return
    from .tracker_eval import TrackerSimulator

    run = Session(data, identity, args, args.seed, args.output)
    if args.resume:
        run.resume(args.resume)
    relabel = None
    if args.rounds and run.stage <= args.rounds:
        from .tracker_pd import Relabeler
        relabel = Relabeler(data, args.mpc)
        run.record("check_worker", **relabel.check_worker())
    sim = TrackerSimulator(data.bank, device=args.device, num_envs=args.num_envs, seed=args.seed)
    try:
        run.closed_loop(sim, relabel)
    finally:
        if relabel is not None:
            relabel.close()
        sim.close()
    run.verify()
    print("PASS", "smoke" if args.smoke else "training", run.step, flush=True)


def evaluate_main(argv):
    from .tracker_eval import TrackerSimulator

    parser = _options()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test", "regression"), default="validation")
    parser.add_argument("--course", type=int, choices=range(4), default=0)
    parser.add_argument("--level", type=int, choices=range(12), default=0)
    args = parser.parse_args(argv)
    _write_options(args)
    data, identity = _dataset(args)
    saved = _load(args.checkpoint)
    group = (args.course, args.level)
    split = {"validation": 1, "test": 2, "regression": 3}[args.split]
    config = saved["signature"]
    if split == 2 and (config["smoke"] or config["validation"] or saved["stage"] <= config["rounds"]):
        raise ValueError("Testing is restricted to the final training checkpoint")
    if split == 2 and group not in saved["groups"]:
        raise ValueError("Test evaluation requires a trained course and level")
    if saved["signature"]["data"] != identity or group not in eligible_groups(data):
        raise ValueError("Checkpoint data changed or no independent evaluation route")
    model = MotionTracker()
    model.load_state_dict(saved["policy"])
    sim = TrackerSimulator(data.bank, device=args.device, num_envs=args.num_envs, seed=args.seed)
    try:
        report, _ = rollout(sim, model.to(args.device), data, group, split, args.num_envs, args.seed)
    finally:
        sim.close()
    report.update(split=args.split, updates=saved["step"], training_data=saved["signature"]["data"],
                  smoke=saved["signature"]["smoke"], validation=saved["signature"]["validation"])
    _write(args.output/"result.json", report)
    print(json.dumps(report), flush=True)
