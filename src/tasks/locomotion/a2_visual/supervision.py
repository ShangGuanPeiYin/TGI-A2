# Copyright (c) 2026-2027 zh
"""真实 PD 转移仅混入 TGI 动力学监督，独立于策略采样和课程统计。"""

from copy import deepcopy

import torch

from agents.supermimic.buffer import Window
from agents.supermimic.interfaces import TaskState
from agents.supermimic.world_model import NormStatistics
from ..go2_supermimic.mdp.state_spec import PREVIOUS_ACTION
from .task import CLIP, COURSE, FRAME, LEVEL


def validate_masks(valid, terminated):
    expected = torch.cat((torch.ones_like(valid[:, :1]), (~terminated[:, :-1]).cumprod(1).bool()), 1)
    if not torch.equal(expected, valid) or (terminated & ~valid).any():
        raise ValueError("PD supervision cannot skip live transitions or cross resets")


def separate_holdout(clip, tick, holdout):
    # 不允许预热 7 拍至末端测量 8 拍中的任何一帧接触独立响应测试及其邻域。
    for c in clip.unique().tolist():
        starts = tick[clip == c]
        for first, last in holdout[c]:
            if ((starts - 7 <= last) & (starts + 8 >= first)).any():
                raise ValueError("PD window overlaps a held-out event")


def _check_layout(data, env, horizon):
    task = env.task
    spec = task.spec
    widths = (spec.state_dim, spec.memory_dim, spec.command_dim, spec.context_dim)
    if data["format"] != "a2_visual_pd_windows_v1" or data["widths"] != widths or horizon != 8:
        raise ValueError("PD task schema mismatch")
    n, dim = len(data["initial"]), sum(widths)
    if not n:
        raise ValueError("Empty PD windows")
    for key, shape, dtype in (
            ("initial", (dim,), torch.float32), ("actions", (horizon, 12), torch.float32),
            ("targets", (horizon, dim), torch.float32), ("valid", (horizon,), torch.bool),
            ("terminated", (horizon,), torch.bool),
            *((k, (), torch.long) for k in ("clip", "course", "level", "frame", "mode", "tick"))):
        x = data[key]
        if x.shape != (n, *shape) or x.dtype != dtype or not torch.isfinite(x).all():
            raise ValueError(f"Invalid PD {key}")
    valid = data["valid"]
    validate_masks(valid, data["terminated"])
    start = TaskState.from_flat(data["initial"], widths)
    final = TaskState.from_flat(data["targets"], widths)
    c, level, clip, frame = (data[k] for k in ("course", "level", "clip", "frame"))
    ids = torch.stack((c, level, clip, frame), 1)
    if not torch.equal(start.memory[:, [COURSE, LEVEL, CLIP, FRAME]], ids.float()):
        raise ValueError("Inconsistent PD trajectory metadata")
    if ((c < 0).any() or (c > 3).any() or (level < 0).any() or (level >= task.bank.available.shape[1]).any()
            or (data["mode"] < 0).any() or (data["mode"] > 2).any()):
        raise ValueError("Invalid PD course, level or mode")
    selected = task.bank.select(c.to(env.device), level.to(env.device)).cpu()
    if (not torch.equal(clip, selected) or (frame < 0).any() or (frame >= task.bank.lengths.cpu()[clip]).any()
            or not torch.equal(final.memory[..., PREVIOUS_ACTION][valid], data["actions"][valid])
            or (final.memory[..., CLIP][valid] != clip[:, None].expand_as(valid)[valid]).any()):
        raise ValueError("Invalid PD clip, frame or action alignment")
    separate_holdout(clip, data["tick"], data["holdout"])
    return Window(start, data["actions"], final, valid, data["terminated"])


class PDWindows:
    """四分之一模型训练窗口来自真机理仿真，其他窗口始终来自本策略的在线物理回放。"""

    def __init__(self, path, env, cfg, bank_path):
        self.data = data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if data["expert"] != str(bank_path.resolve()) or cfg.wm_batch % 4:
            raise ValueError("Expected the same expert directory and a model batch divisible by four")
        self.window = _check_layout(data, env, cfg.wm_window)
        self.device = env.device
        self.size = cfg.wm_batch // 4
        self.signature = dict(path=str(path.resolve()), windows=len(data["clip"]),
                              valid=int(data["valid"].sum()), window_share=.25,
                              seed=data["seed"], format=data["format"])
        self.statistics = None

    def sample(self, device):
        w = self.window.index(torch.randint(len(self.data["clip"]), (self.size,)))
        return Window(w.initial.map(lambda x: x.to(device)), w.actions.to(device),
                      w.targets.map(lambda x: x.to(device)), w.valid.to(device), w.terminated.to(device))

    @torch.no_grad()
    def prepare(self, model):
        # 每个有效拍用其实际前态取探针，不能用窗口首拍几何代替后续的真实输入。
        window = self.window
        norms = deepcopy((model.in_norm, model.out_norm))
        for norm in norms:
            norm.count.zero_()
        for t in range(window.actions.shape[1]):
            rows = window.valid[:, t]
            before = window.initial.index(rows) if not t else window.targets.index((rows, t - 1))
            state = before.map(lambda x: x.to(self.device))
            target = window.targets.index((rows, t)).map(lambda x: x.to(self.device))
            stats = model.prepare_statistics(state, window.actions[rows, t].to(self.device), target)
            for norm, stat in zip(norms, stats, strict=True):
                if not stat.finite:
                    raise FloatingPointError("Nonfinite PD normalization data")
                norm.apply_update(stat)
        self.statistics = tuple(NormStatistics(n.count, n.mean, n.var, n.count > 0) for n in norms)

    @torch.no_grad()
    def add_statistics(self, model, online_count):
        # 新加入来源时重用旧在线分布；每 3 份在线统计合入 1 份完整 PD 分布。
        model.apply_statistics([stat._replace(count=online_count / 3.) for stat in self.statistics])
