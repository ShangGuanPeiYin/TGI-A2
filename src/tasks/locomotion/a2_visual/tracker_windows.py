# Copyright (c) 2026-2027 zh
"""从实际 PD 轨迹构造发令前快照、逐足换步阶段和动作后的物理监督。"""

import numpy as np
from scipy.spatial.transform import Rotation


WINDOW = 2
AUX_WIDTH = 26


def foot_levels(feet, geometry):
    rise, run, count = geometry
    if not count:
        return np.zeros(feet.shape[:-1], dtype=int)
    return (np.floor(feet[..., 0]/run).astype(int)+1).clip(0, count)


def response(qpos, qvel, feet, loads, geometry):
    """全部量取同一物理时刻，足位在该时刻机身系，净空在世界系。"""
    rotation = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_matrix()
    body = (feet-qpos[:, None, :3]) @ rotation
    gap = feet[..., 2]-.032-foot_levels(feet, geometry)*geometry[0]
    return np.concatenate((-rotation[:, 2], qvel[:, 3:6], body.reshape(len(feet), 12),
                           gap, loads >= 6.), 1).astype(np.float32)


def event_ids(feet, loaded, geometry, course, turn):
    """按真实落足区分首下、再下与跟进。相邻事件分界取两次落足的中点。"""
    n = len(feet)
    event = np.zeros(n, np.int64)
    if not course:
        event[turn:] = 4
        return event
    count = geometry[2]
    level = foot_levels(feet, geometry)

    def label(start, end, down):
        if start >= end:
            return
        arrivals = []
        landing = np.full((count, 4), -1, dtype=int)
        for j in range(4):
            last = start
            for k in range(1, count+1):
                target = count-k if down else k
                good = (level[last:end, j] == target) & loaded[last:end, j]
                hits = np.flatnonzero(good)
                if not len(hits):
                    raise ValueError(f"Missing support on tread {target}, foot {j}")
                last += int(hits[0])
                category = (1 if k == 1 else 2) if down and j >= 2 else 3 if down or j >= 2 else 1
                arrivals.append((last, category))
                landing[k-1, j] = last
        if down and (landing[:, 2:].min(1) >= landing[:, :2].min(1)).any():
            raise ValueError("Front foot arrived before hind support")
        arrivals.sort()
        for i, (t, category) in enumerate(arrivals):
            begin = max(start, t-24) if not i else (arrivals[i-1][0]+t+1)//2
            finish = min(end, t+12) if i+1 == len(arrivals) else (arrivals[i+1][0]+t+1)//2
            event[begin:finish] = category
        event[finish:end] = 4

    if course in (1, 3):
        label(0, turn if course == 3 else n, False)
    if course in (2, 3):
        label(turn if course == 3 else 0, n, True)
    return event


def windows(pd, initial_feet, initial_load, geometry, course, turn):
    """额外监督从动作后第一拍开始。末尾不可跨片段借帧，掩码外全置零。"""
    n = len(pd["action"])
    end_load = pd["load"][:, -1]
    loads = np.vstack((initial_load, end_load[:-1]))
    feet = np.concatenate((initial_feet[None], pd["next_feet"][:-1]))
    loaded = loads >= 6.
    last = np.maximum.accumulate(np.where(loaded, np.arange(n)[:, None], 0), axis=0)
    anchor = feet[last, np.arange(4)]
    aux = np.zeros((n, WINDOW, AUX_WIDTH), np.float32)
    mask = np.zeros((n, WINDOW), bool)
    future = response(pd["next_qpos"], pd["next_qvel"], pd["next_feet"], end_load, geometry)
    for j in range(WINDOW):
        aux[:n-j, j] = future[j:]
        mask[:n-j, j] = True
    return dict(pd_feet=feet.astype(np.float32), loaded=loaded, pd_contact=loads > 0.,
                anchor=anchor.astype(np.float32), warmstart=pd["warmstart"].astype(np.float32),
                event=event_ids(feet, loaded, geometry, course, turn), aux=aux, aux_valid=mask)
