# Copyright (c) 2026-2027 zh
"""固定地形的 MPC 专家库。发令前对时，局部世界坐标，四元数 wxyz，足序 FL FR RL RR。"""

from pathlib import Path

import numpy as np
import torch

from ..go2_supermimic.mdp.reference_rotations import quat_to_mat
from .course import FLAT, LEVELS


def _read(path):
    """只接受闭环记录的控制帧，防止把高频 WBC 力矩或异构的历史日志当成策略动作。"""
    with np.load(path, allow_pickle=False) as src:
        fields = {key: src[key] for key in ("course", "level", "geometry", "dt", "time",
                                             "qpos", "qvel", "feet", "command", "contact")}
    c, level = fields["course"].item(), fields["level"].item()
    if type(c) is not int or type(level) is not int or c not in range(4) or level not in range(len(LEVELS)):
        raise ValueError(f"Invalid course or level in {path}")
    rise, run, count = fields["geometry"]
    if c == FLAT:
        if level or rise or run or count:
            raise ValueError(f"Unexpected flat scene in {path}")
    else:
        h, d, low, high = LEVELS[level]
        if not np.allclose([rise, run], [h, d]) or not low <= count <= high or count != int(count):
            raise ValueError(f"Expert geometry disagrees with level in {path}")
    time = fields["time"]
    if (time.ndim != 1 or len(time) < 2 or not np.isclose(fields["dt"], .02)
            or not np.allclose(time, np.arange(len(time)) * .02, rtol=0., atol=2e-5)):
        raise ValueError(f"Expected continuous 50 Hz timeline in {path}")
    for name, shape in (("qpos", (19,)), ("qvel", (18,)), ("feet", (4, 3)),
                        ("command", (3,)), ("contact", (4,))):
        data = fields[name]
        if data.shape != (len(time), *shape) or not np.isfinite(data).all():
            raise ValueError(f"Invalid {name} in {path}")
    if not np.allclose(np.linalg.norm(fields["qpos"][:, 3:7], axis=-1), 1., atol=1e-4):
        raise ValueError(f"Expected normalized quaternions in {path}")
    if fields["contact"].dtype != np.bool_:
        raise ValueError(f"Expected measured support mask in {path}")
    return fields


class ExpertBank:
    """同一课程等级对应一条带几何的轨迹，末端以最后一帧填充，不跨片段拼接。"""

    @classmethod
    def load(cls, path, device):
        paths = sorted(Path(path).glob("*.npz"))
        if not paths:
            raise ValueError(f"No MPC trajectories found under {path}")
        return cls([_read(p) for p in paths], device)

    def __init__(self, records, device):
        lookup = torch.full((4, len(LEVELS)), -1, dtype=torch.long)
        for i, r in enumerate(records):
            c, k = int(r["course"]), int(r["level"])
            if lookup[c, k] >= 0:
                raise ValueError(f"Ambiguous MPC trajectory at course={c}, level={k}")
            if c == FLAT:
                lookup[c, :] = i
            else:
                lookup[c, k] = i
        self._lookup = lookup.to(device)
        self.available = self._lookup >= 0
        self.geometry = torch.as_tensor(np.stack([r["geometry"] for r in records]),
                                        dtype=torch.float32, device=device)
        lengths = [len(r["time"]) for r in records]
        self.lengths = torch.tensor(lengths, device=device)
        self._offset = torch.arange(10, device=device) * 5
        self._stride = torch.arange(3, device=device)

        def padded(key, dtype=torch.float32):
            data = [r[key][np.arange(max(lengths)).clip(max=n - 1)] for r, n in zip(records, lengths)]
            return torch.as_tensor(np.stack(data), dtype=dtype, device=device)

        self.qpos = padded("qpos")
        self.qvel = padded("qvel")
        self.feet = padded("feet")
        self.command = padded("command")
        self.contact = padded("contact", torch.bool)

    def select(self, course, levels):
        """课程调度器在切换前检查 available，避免负索引误用其他运动。"""
        idx = self._lookup[course, levels]
        torch._assert_async((idx >= 0).all(), "No expert for this course and level")
        return idx

    def reference(self, clip_id, frame, xyz, quat):
        """参考关节位置 12、速度 12、当前机身系相对位移 3 与相对姿态前两列 6。"""
        ids = clip_id[:, None]
        t = torch.minimum(frame[:, None] + self._offset, self.lengths[ids] - 1)
        q = self.qpos[ids, t]
        dq = self.qvel[ids, t, 6:]
        rot = quat_to_mat(quat)
        delta = (q[..., :3] - xyz[:, None, :]) @ rot
        rel = rot.transpose(-1, -2)[:, None] @ quat_to_mat(q[..., 3:7])
        rot6 = rel[..., :2].transpose(-1, -2).flatten(-2)
        return torch.cat((q[..., 7:], dq, delta, rot6), dim=-1)

    @torch.no_grad()
    def match(self, clip_id, frame, xyz, feet, loaded, command):
        """在原地、正常推进、追赶一拍中选择。以承重高度标识踏面，禁止跨换足跳帧。"""
        ids = clip_id[:, None]
        t = torch.minimum(frame[:, None] + self._stride, self.lengths[ids] - 1)
        delta = self.qpos[ids, t, :3] - xyz[:, None]
        support = self.contact[ids, t]
        # 相距至少一层时放大垂直错位，平地不除零；仅已有承重的足能确定层号。
        height = self.geometry[clip_id, 0].clamp_min(.10)[:, None, None]
        step_error = ((self.feet[ids, t, :, 2] - feet[:, None, :, 2]) / height).round().abs()
        loaded = loaded[:, None].bool()
        mismatch = (loaded != support).float() + step_error * (support & loaded)
        # 同步点优先推进一拍，避免等速或静止片段因目标相同而冻结参考时钟。
        progress = delta[..., 0] * command[:, :1].sign()
        score = delta.square().sum(-1) + .002 * mismatch.sum(-1)
        score += .00035 * (self._stride - 1).abs() + .005 * progress.relu()
        # 若将跨越触地、离地或换向，只允许进一拍。由任务单独判断持续无进展。
        transition = (support[:, 1:] != support[:, :-1]).any(-1).any(-1)
        signs = self.command[ids, t, 0].sign()
        transition |= (signs[:, 1:] != signs[:, :-1]).any(-1)
        # 在控制器与专家存在一拍触地偏差时，不能永远等在换足前。
        # 仅在落后至少 4 cm 时允许等待；未收到倒退指令前不进入返回段。
        wait = progress[:, 0] >= .04
        reverse = (signs[:, 0] >= 0) & (signs[:, 1] < 0) & (command[:, 0] >= 0)
        score[:, 0].masked_fill_(~(wait | reverse), torch.inf)
        score[:, 1].masked_fill_(reverse, torch.inf)
        score[:, 2].masked_fill_(transition, torch.inf)
        return t.gather(1, score.argmin(1, keepdim=True)).squeeze(1)
