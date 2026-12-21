# Copyright (c) 2026-2027 zh
"""内容：沿地形 +x 的 A2 路线误差，真值里程计与想象位姿复用相同坐标约定。"""

import torch

from .reference_state import POSE
from .state_spec import CONTEXT_DIM


def route_errors(state, reverse_course=False):
    """返回纠正航向所需的转角、机器人相对出生中线的有符号横偏（向左为正）。"""
    pose = state.physical[:, POSE]
    heading = -pose[:, 2]
    if reverse_course:
        heading = heading + (state.command[:, 0] < 0) * torch.pi
    return heading, pose[:, 1] - state.context[:, CONTEXT_DIM]


def route_observation(state, reverse_course=False):
    heading, lateral = route_errors(state, reverse_course)
    return torch.stack((heading.sin(), heading.cos(), lateral), dim=-1)
