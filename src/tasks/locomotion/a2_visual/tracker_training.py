# Copyright (c) 2026-2027 zh
"""运动跟踪器离线克隆、闭环纠偏、独立留出评估与原子断点。"""

import argparse
import json
from pathlib import Path
import time

import torch

from .tracker import MotionTracker, imitation_step, labels, measure, mixed_order
from .tracker_course import TrackerCourse, Visits, eligible_groups, rollout


FORMAT = "a2_motion_tracker_v1"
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
                              validation=args.validate, sampling="balanced_v1", mpc=str(args.mpc.resolve()) if args.mpc is not None else None)
        self.course = TrackerCourse(eligible_groups(data))
        torch.manual_seed(seed)
        self.policy = MotionTracker().to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=args.lr)
        self.corrections = []
        self.stage = self.epoch = self.cursor = self.step = 0
        self.seconds = 0.
        self.collected = False
        self.last_trained = []
        self.sums = torch.zeros(4, device=self.device)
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
                     stage=self.stage, step=self.step, groups=self.last_trained)
        _atomic(self.path/f"model_{self.step}.pt", state)
        state.update(optimizer=self.optimizer.state_dict(), epoch=self.epoch, cursor=self.cursor,
                     seconds=self.seconds, sums=self.sums, peak=self.peak, corrections=self.corrections,
                     levels=self.course.levels, mastered=self.course.mastered, collected=self.collected)
        _atomic(self.path/"latest.pt", state)

    def resume(self, path):
        saved = _load(path)
        if saved["signature"] != self.signature or "optimizer" not in saved:
            raise ValueError("Expected a full checkpoint with identical data and training configuration")
        self.policy.load_state_dict(saved["policy"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.course.levels, self.course.mastered = saved["levels"], saved["mastered"]
        self.last_trained = saved["groups"]
        for key in ("stage", "epoch", "cursor", "step", "seconds", "corrections", "collected"):
            setattr(self, key, saved[key])
        self.sums.copy_(saved["sums"])
        self.peak.copy_(saved["peak"])

    def training_set(self, groups):
        original = labels(self.data, 0, groups)
        added = [r for r in self.corrections if (r["course"], r["level"]) in groups]
        if not added:
            return original
        return tuple(torch.cat([x, *(row[k].to(self.device) for row in added)])
                     for x, k in zip(original, ("history", "reference", "action"), strict=True))

    def fit(self, groups):
        args = self.args
        dataset = self.training_set(groups)
        verified = sum(len(r["action"]) for r in self.corrections if (r["course"], r["level"]) in groups)
        nominal = len(dataset[0])-verified
        self.last_trained = groups
        self.policy.train()
        while self.epoch < (args.round_epochs if self.stage else args.epochs):
            key = self.seed + self.stage*1_000_000 + self.epoch
            order, corrected_count = mixed_order(nominal, verified, key)
            order, n = order.to(self.device), len(order)
            while self.cursor < n:
                indices = order[self.cursor:self.cursor+args.batch_size]
                batch = tuple(x.index_select(0, indices) for x in dataset)
                _sync(self.device)
                begin = time.monotonic()
                terms = imitation_step(self.policy, self.optimizer, batch,
                                       corrected=indices >= nominal if corrected_count else None)
                _sync(self.device)
                elapsed = time.monotonic()-begin
                if self.step:
                    self.seconds += elapsed
                self.step += 1
                self.cursor += len(indices)
                self.sums[:2] += len(indices)*terms[:2]
                if corrected_count:
                    self.sums[2:] += terms[2:]
                self.peak = torch.maximum(self.peak, terms[1])
                if self.step % args.save_interval == 0:
                    self.save()
            self.epoch += 1
            loss, mean_grad = (self.sums[:2]/n).tolist()
            source_loss, target_loss = self.sums[2:].tolist()
            self.record("fit", labels=n, nominal=nominal, verified=verified, corrected=corrected_count,
                        nominal_huber=source_loss/nominal if corrected_count else loss,
                        corrected_huber=target_loss/corrected_count if corrected_count else None,
                        train_huber=loss, grad_norm=mean_grad, peak_grad=float(self.peak))
            self.cursor = 0
            self.sums.zero_()
            self.peak.zero_()
        if not all(p.isfinite().all() for p in self.policy.parameters()):
            raise FloatingPointError("Nonfinite tracker weights")
        self.policy.eval()
        self.record("validation_labels", groups=groups, **measure(
            self.policy, labels(self.data, 1, groups), args.batch_size))

    def collect(self, sim, relabel, groups):
        # 竞争课程平分候选额度。被拒样本不套用曾经出现的动作，也不填充为有效标签。
        count, extra = divmod(self.args.labels_per_round, len(groups))
        accepted = 0
        for j, (course, level) in enumerate(groups):
            seed = self.seed + 100_000 + self.stage*100 + j
            visits = Visits(count+int(j < extra), self.device, seed)
            report, clips = rollout(sim, self.policy, self.data, (course, level), 0, self.args.num_envs,
                                    seed, observer=visits)
            rows, stats = visits.validated(relabel, clips, course, level, self.corrections)
            if len(rows["action"]):
                self.corrections.append(rows)
            accepted += len(rows["action"])
            self.record("relabel", rollout=report, **stats)
        self.collected = True
        self.record("aggregation", new_labels=accepted, verified=sum(len(r["action"]) for r in self.corrections))
        self.save()

    def closed_loop(self, sim, relabel):
        if self.stage > self.args.rounds:
            # 所有门控已完成，断点可能恰好位于终验前。只在新目录保存原训练状态并重新终验。
            self.save()
            self.record("resume_final_evaluation", groups=self.last_trained)
        while self.stage <= self.args.rounds:
            groups = self.course.groups()
            if self.stage and not self.collected:
                self.collect(sim, relabel, groups)
            self.fit(groups)
            reports = [rollout(sim, self.policy, self.data, g, 1, self.args.num_envs,
                               self.seed+200_000+self.stage*100+j)[0] for j, g in enumerate(groups)]
            self.course.update(reports)
            self.record("validation_gate", reports=reports, next_groups=self.course.groups(),
                        mastered=self.course.mastered, missing_data=self.course.unavailable())
            self.stage += 1
            self.epoch = 0
            self.collected = False
            self.save()
        # 冒烟和调试只能使用验证集，最终独立测试轨迹仅在正式训练结束后进入推理。
        split = 1 if self.args.smoke else 2
        event = "smoke_validation" if self.args.smoke else "held_out_test"
        results = [rollout(sim, self.policy, self.data, g, split, self.args.num_envs,
                           self.seed+300_000+j)[0] for j, g in enumerate(self.last_trained)]
        self.record(event, reports=results, groups=self.last_trained,
                    **measure(self.policy, labels(self.data, split, self.last_trained), self.args.batch_size))
        _write(self.path/"result.json", dict(event=event, reports=results, updates=self.step,
                                             update_seconds=self.seconds, missing_data=self.course.unavailable()))

    def verify(self):
        # 用全新模型和优化器恢复，核对末次更新、聚合数据、预测与 Adam 步数。
        restored = Session(self.data, self.signature["data"], self.args, self.seed, self.path)
        restored.resume(self.path/"latest.pt")
        sample = labels(self.data, 1, self.last_trained)
        inputs = tuple(x[:8] for x in sample[:2])
        with torch.no_grad():
            if (not self.step or restored.step != self.step or restored.stage != self.stage
                    or len(restored.corrections) != len(self.corrections)
                    or not torch.equal(restored.policy(*inputs), self.policy(*inputs))
                    or not restored.optimizer.state
                    or any(int(v["step"]) != self.step for v in restored.optimizer.state.values())):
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
        _write(args.output/"validation.json", dict(seeds=seeds, update_seconds=elapsed,
                                                  complete=elapsed >= VALIDATE_SECONDS))
        if elapsed >= VALIDATE_SECONDS:
            return
    raise RuntimeError("Validation seed budget exhausted before 600 seconds of optimization")


def train_main(argv):
    parser = _options()
    parser.add_argument("--mpc", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--lr", default=.0003, type=float)
    parser.add_argument("--epochs", default=150, type=int)
    parser.add_argument("--rounds", default=10, type=int)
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
        if args.device != "cpu" or args.resume:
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
    sim = TrackerSimulator(data.bank, device=args.device, num_envs=args.num_envs, seed=args.seed)
    try:
        run.closed_loop(sim, relabel)
    finally:
        sim.close()
    run.verify()
    print("PASS", "smoke" if args.smoke else "training", run.step, flush=True)


def evaluate_main(argv):
    from .tracker_eval import TrackerSimulator

    parser = _options()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--course", type=int, choices=range(4), default=0)
    parser.add_argument("--level", type=int, choices=range(12), default=0)
    args = parser.parse_args(argv)
    _write_options(args)
    data, identity = _dataset(args)
    saved = _load(args.checkpoint)
    group = (args.course, args.level)
    split = 1 if args.split == "validation" else 2
    config = saved["signature"]
    if split == 2 and (config["smoke"] or config["validation"] or saved["stage"] <= config["rounds"]):
        raise ValueError("Testing is restricted to the final training checkpoint")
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
