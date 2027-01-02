# Copyright (c) 2026-2027 zh
"""运动跟踪器的完整路线数据。本体按 PD 实际执行对时，参考使用 MPC 的原始运动。"""

from pathlib import Path

import torch

from ..go2_supermimic.mdp.reference_rotations import quat_to_mat
from .course import FLAT, LEVELS
from .expert import ExpertBank
from .tracker_windows import AUX_WIDTH, WINDOW


FORMAT = "a2_tracker_pd_routes_v1"
WINDOW_FORMAT = "a2_tracker_pd_windows_v2"
HISTORY = 10
DEFAULT = (-.1, .9, -1.8, .1, .9, -1.8)*2


def proprio(qpos, qvel, previous_action):
    """输入为 MuJoCo 自由关节姿态和速度。旋转速度已在机身系，四元数采用 wxyz。"""
    gravity = -quat_to_mat(qpos[..., 3:7])[..., 2, :]
    return torch.cat((gravity, qvel[..., 3:6], qpos[..., 7:]-qpos.new_tensor(DEFAULT),
                      qvel[..., 6:], previous_action), -1)


class TrackerBank(ExpertBank):
    """同档可以有多条独立轨迹。按课程查询仅用于构建场景，实际执行显式指定片段。"""

    def __init__(self, routes, device):
        index = torch.full((4, len(LEVELS)), -1, dtype=torch.long)
        for i, route in enumerate(routes):
            course, level = route["course"], route["level"]
            if index[course, level] < 0:
                index[course, level] = i
                if course == FLAT:
                    index[course, :] = i
        self._lookup = index.to(device)
        self.available = self._lookup >= 0
        self.course = torch.tensor([r["course"] for r in routes], device=device)
        self.level = torch.tensor([r["level"] for r in routes], device=device)
        self._offset = torch.arange(10, device=device)*5
        self._stride = torch.arange(3, device=device)
        self.geometry = torch.tensor([r["geometry"] for r in routes], dtype=torch.float32, device=device)
        self.lengths = torch.tensor([len(r["action"]) for r in routes], device=device)
        t = torch.arange(int(self.lengths.max()))
        for key in ("qpos", "qvel", "feet", "contact", "command"):
            rows = [r[key][t.clamp_max(len(r[key])-1)] for r in routes]
            setattr(self, key, torch.stack(rows).to(device))

    def reference(self, clip_id, frame, xyz, quat):
        base = super().reference(clip_id, frame, xyz, quat)
        ids = clip_id[:, None]
        t = torch.minimum(frame[:, None]+self._offset, self.lengths[ids]-1)
        feet = self.feet[ids, t].flatten(1, 2)
        relative = (feet-xyz[:, None]) @ quat_to_mat(quat)
        return torch.cat((base, relative.reshape(len(frame), 10, 12), self.contact[ids, t].float()), -1)


def validate(routes):
    """按整条运动计划分割平地，同一起步布局的各方向只能位于同一集合。"""
    groups, sources, routes_seen = {}, set(), set()
    if not routes:
        raise ValueError("Empty tracker data")
    for route in routes:
        source, split = route["source"], route["split"]
        if source in sources or split not in (0, 1, 2, 3):
            raise ValueError("Duplicate source or invalid split")
        sources.add(source)
        c, level = route["course"], route["level"]
        h, d, n = route["geometry"]
        if c not in range(4) or level not in range(len(LEVELS)):
            raise ValueError("Unknown course or level")
        if c == FLAT:
            if level or h or d or n:
                raise ValueError("Invalid flat layout")
            group = ("flat", *route["plan"])
        else:
            rise, run, low, high = LEVELS[level]
            if (rise, run) != (h, d) or not low <= n <= high:
                raise ValueError("Invalid stair layout")
            # 只有 1–2 种级数时以实测初始距离区分布局，不等同于未见尺寸泛化。
            x = float(route["qpos"][0, 0])
            offset = x-(n-1)*d-.44 if c == 2 else -x-1.
            group = ("stairs", h, d, n, round(offset, 4) if high-low < 2 else 0.)
        plan = (group, c, round(offset, 4) if c != FLAT else 0.)
        if plan in routes_seen:
            raise ValueError("Duplicate tracker plan")
        routes_seen.add(plan)
        if groups.setdefault(group, split) != split:
            raise ValueError("Tracker route leaked across splits")
        count = len(route["action"])
        if count < 2 or not route["exact_replay"] or not route["valid"].any():
            raise ValueError("Missing physically validated actions")
        for key, shape in (("qpos", (19,)), ("qvel", (18,)), ("feet", (4, 3)), ("contact", (4,)),
                           ("command", (3,)), ("pd_qpos", (19,)), ("pd_qvel", (18,)), ("motor", (36,)),
                           ("action", (12,)), ("valid", ())):
            tensor = route[key]
            dtype = torch.bool if key in ("contact", "valid") else torch.float32
            if tensor.shape != (count, *shape) or tensor.dtype != dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid {key} in tracker route {source}")
        if (not torch.equal(route["qpos"][0], route["pd_qpos"][0]) or route["pd_qvel"][0].any()
                or route["motor"][0].any()):
            raise ValueError("Invalid tracker initial state")


class TrackerData:
    @classmethod
    def load(cls, path, device):
        data = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
        if data["format"] not in (FORMAT, WINDOW_FORMAT):
            raise ValueError("Expected physically verified A2 tracker routes")
        result = cls(data["routes"], device)
        if data["format"] == WINDOW_FORMAT and not result.has_windows:
            raise ValueError("Missing measured PD snapshots")
        return result

    def __init__(self, routes, device):
        validate(routes)
        self.bank = bank = TrackerBank(routes, device)
        self.sources = [r["source"] for r in routes]
        self.clip = torch.arange(len(routes), device=device).repeat_interleave(bank.lengths)
        self.starts = bank.lengths.cumsum(0)-bank.lengths
        self.tick = torch.arange(len(self.clip), device=device)-self.starts[self.clip]
        for k in ("course", "level", "split"):
            setattr(self, k, torch.tensor([r[k] for r in routes], device=device)[self.clip])
        for k in ("pd_qpos", "pd_qvel", "motor", "action", "valid"):
            setattr(self, k, torch.cat([r[k] for r in routes]).to(device))
        previous = torch.roll(self.action, 1, 0)
        previous[self.starts] = 0.
        frames = proprio(self.pd_qpos, self.pd_qvel, previous)
        offsets = torch.arange(1-HISTORY, 1, device=device)
        history = self.starts[self.clip, None]+(self.tick[:, None]+offsets).clamp_min(0)
        # 只把当前训练批次送到策略设备，防止长路线的重复历史与参考窗口常驻显存。
        self.history = frames.cpu()[history.cpu()]
        self.reference = torch.empty(len(self.tick), 10, 49)
        for start in range(0, len(self.tick), 4096):
            s = slice(start, start+4096)
            self.reference[s] = bank.reference(self.clip[s], self.tick[s],
                                               self.pd_qpos[s, :3], self.pd_qpos[s, 3:7]).cpu()

        self.has_windows = "aux" in routes[0]
        if any(("aux" in r) != self.has_windows for r in routes):
            raise ValueError("Inconsistent tracker window schema")
        if self.has_windows:
            self._load_windows(routes, device)

    def _load_windows(self, routes, device):
        # 相同首拍输入即构成共享前缀。即使来自不同名义尺寸，也不能跨集合。
        prefixes = {}
        for i, r in zip(self.starts.tolist(), routes, strict=True):
            key = (self.history[i].numpy().tobytes(), self.reference[i].numpy().tobytes())
            if prefixes.setdefault(key, r["split"]) != r["split"]:
                raise ValueError("Shared tracker prefix crossed a split boundary")
        shapes = dict(pd_feet=(4, 3), loaded=(4,), pd_contact=(4,), anchor=(4, 3), warmstart=(18,),
                      event=(), aux=(WINDOW, AUX_WIDTH), aux_valid=(WINDOW,))
        for name, shape in shapes.items():
            dtype = torch.bool if name in ("loaded", "pd_contact", "aux_valid") else (
                torch.long if name == "event" else torch.float32)
            for r in routes:
                x = r[name]
                if x.shape != (len(r["action"]), *shape) or x.dtype != dtype or not torch.isfinite(x).all():
                    raise ValueError(f"Invalid PD window field {name}")
            setattr(self, name, torch.cat([r[name] for r in routes]).to(device))
        expected = self.tick[:, None]+torch.arange(WINDOW, device=device) < self.bank.lengths[self.clip, None]
        if (not torch.equal(expected, self.aux_valid) or self.aux[~expected].any()
                or (self.loaded & ~self.pd_contact).any() or ((self.event < 0) | (self.event > 4)).any()):
            raise ValueError("Invalid PD response or event boundary")

    def snapshot(self, clip, tick):
        """恢复闭环执行前状态，不把专家控制器的内部状态当作动作历史。"""
        if not self.has_windows:
            raise ValueError("Snapshot requires measured PD windows")
        if ((clip < 0) | (clip >= len(self.starts))).any() or ((tick < 0) | (tick >= self.bank.lengths[clip])).any():
            raise ValueError("Snapshot outside route")
        index = self.starts[clip]+tick
        return dict(clip=clip, tick=tick, qpos=self.pd_qpos[index], qvel=self.pd_qvel[index],
                    warmstart=self.warmstart[index], motor=self.motor[index], ctrl=self.motor[index, -12:],
                    time=tick*.02, history=self.history[index.cpu()].to(index.device), feet=self.pd_feet[index],
                    loaded=self.loaded[index], contact=self.pd_contact[index], anchor=self.anchor[index])
