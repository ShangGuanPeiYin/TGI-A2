# Copyright (c) 2026-2027 zh
"""内容：用实际走完全程或登上平台的结果调节每个环境的难度。"""

import math

import torch

from .a2_course import APPROACH, COUNT, FLAT_GOAL, HALF_WIDTH
from .curriculums import TerrainCurriculum
from .a2_course_terrain import V5_LAYOUTS, course_segments, stair_dimensions, stair_layouts


class A2CourseCurriculum(TerrainCurriculum):
    def __init__(self, terrain_map, num_envs, max_init_level=0, *, enabled=True, episode_length_s=12., device="cpu"):
        super().__init__(terrain_map, num_envs, max_init_level, enabled=enabled, episode_length_s=episode_length_s, device=device)
        self.frontier = torch.zeros_like(self.levels)
        # 固定平地对照组用于同地形回滚指标，不随课程解锁切换地形。
        self.flat_control = torch.arange(num_envs, device=device) % 32 == 0
        self.streak = torch.zeros_like(self.frontier)
        self.stages = torch.zeros_like(self.frontier)
        self.hold_time = torch.zeros(num_envs, device=device)
        self.two_flights = terrain_map.cols == 4
        self.v2 = terrain_map.cfg.course_v2
        self.v4 = terrain_map.cfg.course_v4
        self.v6 = terrain_map.cfg.course_v6
        if self.v6:
            from .a2_v6 import ReverseSchedule, trot_speeds
            self.schedule = ReverseSchedule(self.device, terrain_map.cfg.core_rows, posture=terrain_map.cfg.posture_course,
                                            trot=terrain_map.cfg.trot_course, tgi=terrain_map.cfg.tgi)
            if self.schedule.trot:
                self.trot_ranges = torch.tensor([[trot_speeds(h, down) for h in stair_dimensions(terrain_map.cfg)[0]]
                                                 for down in (False, True)], device=self.device)
            self.reverse = torch.zeros_like(self.flat_control)
        self.flat_specialist = self.two_flights and not self.v2
        self.flat_eval_streak = 0
        self.route_segment = torch.zeros_like(self.levels)
        self.route_valid = torch.ones_like(self.levels, dtype=torch.bool)
        self.max_drift = torch.zeros(num_envs, device=device)
        self.speeds = torch.tensor((.3, .5, .6), device=device)
        if self.two_flights:
            self.segments = course_segments(terrain_map.cfg, device)
        self.heights, treads = stair_dimensions(terrain_map.cfg)
        self.attempted = torch.zeros(len(terrain_map.family_names) * len(self.heights), dtype=torch.long, device=device)
        self.sgs = None
        self.guided_trot = None
        self.explore = None
        if self.v6 and terrain_map.cfg.tgi:
            from agents.supermimic.tgi import SuccessWindow
            self.sgs = SuccessWindow(self.schedule.paths, len(self.heights), device)
            if self.schedule.trot:
                from .a2_trot_quality import GuidedTrot
                self.guided_trot = GuidedTrot(self.hold_time)
            if self.schedule.paced:
                # 25 行中 4–20 cm 的每个布局都可探索，22 cm 仍随课程解锁。
                self.explore = torch.tensor([.04 <= h <= .20 for h in self.heights], device=device)
                self.long20 = next(i for i, (h, layout) in enumerate(zip(self.heights, stair_layouts(terrain_map.cfg)))
                                   if h == .20 and layout == (40,))
                self.session_starts = torch.zeros_like(self.attempted).view(4, -1)
        self.passed = torch.zeros_like(self.attempted)
        self.fallen = torch.zeros_like(self.attempted)
        self.treads = torch.tensor(treads, device=device)
        self.rises = torch.tensor(self.heights, device=device)
        if self.v2:
            self._init_mixed_course(num_envs)

    def _init_mixed_course(self, num_envs):
        # 按环境固定分组，避免快结束的平地回合挤占楼梯采样。对照行计入平地份额。
        control = self.flat_control
        rank = (~control).long().cumsum(0) - 1
        self.v3 = self.map.cfg.course_v3
        flat_share, rough_share = (.10, .15) if self.v3 else (.15, .20)
        if self.v4:
            flat_share, rough_share = .20, .10
            # 两次独立步态验收达标后提高连续 20 cm 楼梯采样。
            self.layouts = stair_layouts(self.map.cfg)
            if self.layouts[:len(V5_LAYOUTS)] == V5_LAYOUTS:
                shares = [[.02] * 7 + [.06, .10, .10, .20, .10, .15, .15],
                          [.01] * 7 + [.03, .05, *self.map.cfg.v5_promoted_20cm]]
            else:
                shares = [[.05, .10, .15, .10, .20, .10, .15, .15],
                          [.03, .05, .07, .08, .17, .10, .20, .30]]
            if not self.v6:
                self.layout_cdf = torch.tensor(shares, device=self.device).cumsum(1)[:, :-1].contiguous()
            # 连续路线按中点分为两半；双段路线在中间平台两侧分段。
            self.mid = torch.tensor([1 + (row[0] if len(row) == 2 else row[0] // 2)
                                     for row in self.layouts], device=self.device)
            self.has_landing = torch.tensor([len(row) == 2 for row in self.layouts], device=self.device)
            self.last_tread = torch.tensor([sum(row) + len(row) - 1 for row in self.layouts], device=self.device)
            index = torch.arange(self.segments.shape[2], device=self.device)
            self.first_mask = (index > 0) & (index < self.mid[:, None])
            self.second_mask = ((index >= (self.mid + self.has_landing)[:, None])
                                & (index <= self.last_tread[:, None]))
        flat = max(0, int(flat_share * num_envs) - (num_envs + 31) // 32)
        rough = flat + int(rough_share * num_envs)
        if self.v6:
            flat = max(0, round(.20 * num_envs) - (num_envs + 31) // 32)
            rough = flat + round(.10 * num_envs)
        up_share = self.map.cfg.v5_up_share if self.map.cfg.v5_full else .45
        up = rough + (round(.30 * num_envs) if self.v6 else int(up_share * num_envs))
        self.groups = (rank >= flat).long() + (rank >= rough).long() + (rank >= up).long()
        self.groups[control] = 0
        self.family_ids.copy_(self.groups)
        # V2 从 6 cm 上行、8 cm 下行开始晋级，V3 两方向均已解锁最高级。
        targets = [self.max_level] * 2 if self.v3 else [2, 4]
        self.target_levels = torch.tensor(targets, device=self.device)
        if self.v6:
            self.target_levels[:] = torch.tensor(self.schedule.targets(), device=self.device)
        self.window = torch.zeros(2, 500, dtype=torch.int8, device=self.device)
        self.window_count = torch.zeros_like(self.target_levels)
        self.initial_weights = torch.tensor([.15, .35, .60, .80], device=self.device)
        self.first_flight = torch.zeros_like(control)
        self.second_flight = torch.zeros_like(control)
        self.landing_seen = torch.zeros_like(control)
        self.rear_first = torch.zeros_like(control)
        self.under_frames = torch.zeros_like(self.levels)
        self.invalid = torch.zeros_like(control)
        self.low_frames = torch.zeros_like(self.levels)
        self.failure_reasons = torch.zeros(3, num_envs, dtype=torch.bool, device=self.device)
        self.failure_counts = torch.zeros(3, dtype=torch.long, device=self.device)
        self.stalled = torch.zeros_like(control)
        self.stall_anchor = torch.zeros_like(self.hold_time)
        self.stall_clock = torch.zeros_like(self.levels)
        self.max_progress = torch.zeros_like(self.hold_time)
        self.strict_success = torch.zeros_like(control)
        self.last_strict_success = torch.zeros_like(control)
        self.last_stalled = torch.zeros_like(control)
        self.last_rear_first = torch.zeros_like(control)
        self.last_landing_seen = torch.zeros_like(control)
        self.stall_count = torch.zeros_like(self.attempted)
        self.strict_count = torch.zeros_like(self.attempted)
        self.rear_count = torch.zeros_like(self.attempted)
        self.landing_count = torch.zeros_like(self.attempted)
        self.progress_sum = torch.zeros_like(self.attempted, dtype=torch.float32)

    def _sample_mixed(self, ids):
        family = self.groups[ids]
        target = self.target_levels[(family == 3).long()]
        draw = torch.rand(len(ids), device=self.device)
        if self.v6:
            if self.sgs is None:
                stair = self.schedule.sample(family, draw)
            else:
                cdf = self.sgs.distribution(self.schedule.cdf, explore=self.explore)
                stair = (draw[:, None] >= cdf[(family == 3).long()]).sum(1)
            self.reverse[ids] = family == 3
            # 在倒退组保留平地倒走样本，固定平地对照组始终正向行走。
            flat_reverse = (family == 3) & (torch.rand_like(draw) < .10)
            family = torch.where(flat_reverse, 0, family)
        elif self.v4:
            stair = torch.bucketize(draw, self.layout_cdf[int(self.flat_eval_streak >= 2)], right=True)
        elif self.v3:
            # 两方向同分布，按回合抽取 4–11 cm 复习、14、17、20 cm。
            high = self.max_level - 2 + (draw >= .25).long() + (draw >= .50).long()
            review = torch.randint(self.max_level - 2, (len(ids),), device=self.device)
            stair = torch.where(draw < .10, review, high)
        else:
            easier = (torch.rand_like(draw) * target).long()
            stair = torch.where(draw < .20, easier, target + (draw >= .80).long()).clamp_max(self.max_level)
            # 初始上楼混合 4、5、6、7、8 cm，分别为 15%、20%、25%、20%、20%。
            initial = (draw[:, None] >= self.initial_weights).sum(-1)
            stair = torch.where((family == 2) & (target == 2), initial, stair)
        rough = torch.randint(self.map.rows, (len(ids),), device=self.device)
        if self.v6 and self.schedule.posture:
            # 粗糙地 30% 固定最高档，其余均匀复习，合计最高档 33.5%。
            rough = torch.where(draw < .30, self.map.rows - 1, rough)
        level = torch.where(family >= 2, stair, torch.where(family == 1, rough, 0))
        self.family_ids[ids] = family
        self.levels[ids] = level
        self.stages[ids] = torch.where(family >= 2, 3 + 2 * level + (family == 3).long(), family)
        self.frontier[ids] = torch.where(family >= 2, 3 + 2 * target + (family == 3).long(), family)

    def _advance_mixed(self, ids, passed, failed):
        # 环形窗口只接收目标高度的真实完结回合，批量同时结束时保留最后 500 个结果。
        for direction in (0, 1):
            selected = ((self.family_ids[ids] == direction + 2) &
                        (self.levels[ids] == self.target_levels[direction]))
            rows = ids[selected]
            count = self.window_count[direction]
            end = count + len(rows)
            data = passed[rows].to(torch.int8) - failed[rows].to(torch.int8)
            data = data[-500:]
            index = (end - len(data) + torch.arange(len(data), device=self.device)) % 500
            window = self.window[direction]
            window[index] = data
            n = end.clamp_max(500)
            promote = ((end >= 256) & ((window > 0).sum() * 10 >= 7 * n)
                       & ((window < 0).sum() * 20 <= 3 * n) & (self.target_levels[direction] < self.max_level))
            if self.v6:
                promote.zero_()
            self.target_levels[direction] += promote.long()
            self.window_count[direction] = torch.where(promote, 0, end)
            window.masked_fill_(promote, 0)

    def failure_flags(self, task, final):
        """倾覆、连续三帧低净空和走廊越界分别计数。"""
        clearance, lane = task.a2_failure_margins(final)
        self.low_frames = torch.where(clearance < task.cfg.reward.min_clearance, self.low_frames + 1, 0)
        self.failure_reasons[0] = final.physical[:, 3] > -math.cos(task.cfg.reward.fall_angle)
        self.failure_reasons[1] = self.low_frames >= 3
        if self.sgs is not None:
            self.failure_reasons[1] |= task.tgi_geometry.base_clearance(task.generalized_state(final)) < 0
        self.failure_reasons[2] = lane > 0.
        return self.failure_reasons.any(0)

    def update_reverse_schedule(self, counts):
        paused = self.schedule.update(counts)
        self._sync_reverse_targets()
        return paused

    def _sync_reverse_targets(self):
        levels = torch.tensor(self.schedule.targets(), device=self.device)
        changed = levels != self.target_levels
        self.window_count[changed] = 0
        self.window[changed] = 0
        self.target_levels.copy_(levels)

    def set_flat_specialist(self, enabled):
        self.flat_specialist = enabled
        if self.v6 and enabled:
            self.reverse.zero_()
        if enabled:
            self.family_ids.zero_()
            self.levels.zero_()
            self.stages.zero_()

    def set_route(self, family, level):
        """评估调用后各行锁定指定路线，后续 reset 不重新抽样。"""
        self.enabled = False
        self.family_ids[:] = family
        self.levels[:] = level
        if self.v6:
            self.reverse.copy_(self.family_ids == 3)

    def sample(self, ids):
        if self.flat_specialist:
            self.family_ids[ids] = 0
            self.levels[ids] = 0
            self.stages[ids] = 0
            return
        if not self.enabled:
            return
        if self.v2:
            self._sample_mixed(ids)
            return
        limit = self.frontier[ids]
        draw = torch.rand(ids.numel(), device=self.device)
        if self.map.cfg.stairs_only:
            # 只复习已解锁的楼梯，首次直接练习 4 cm 上行。
            limit = limit.clamp_min(3)
            self.frontier[ids] = torch.where(self.flat_control[ids], 0, limit)
            easier_stair = 3 + (torch.rand_like(draw) * (limit - 3)).long()
            stages = torch.where(draw < .15, easier_stair, limit)
        else:
            # 已解锁的环境保留 15% 平地、20% 粗糙和 15% 较早挑战。
            stages = torch.where(draw < .15, 0, limit)
            rough_replay = ((draw >= .15) & (draw < .35)) & (limit >= 2)
            stages = torch.where(rough_replay, 2, stages)
            easier = ((draw >= .35) & (draw < .50)) & (limit > 2)
            stages = torch.where(easier, (torch.rand_like(draw) * limit).long(), stages)
        stages = torch.where(self.flat_control[ids], 0, stages)
        families = torch.where(stages == 0, 0, torch.where(stages <= 2, 1, 2))
        # 第一批崎岖面为第 1 行（轻微起伏），熟练环境复习时升至最终配置。
        rough_level = torch.where(stages == 1, 1, (limit - 2).clamp(0, 2) + 3)
        levels = torch.where(families == 1, rough_level, (stages - 3).clamp_min(0))
        if self.two_flights:
            # 每个高度先完成上行，再在同高度完成下行，两个方向各自累积连续通关。
            stair_index = (stages - 3).clamp_min(0)
            levels = torch.where(stages >= 3, stair_index // 2, levels)
            families = torch.where(stages >= 3, 2 + stair_index % 2, families)
        self.stages[ids], self.levels[ids], self.family_ids[ids] = stages, levels, families

    def reset(self, ids, positions):
        if self.explore is not None and self.enabled:
            # 只统计本次训练真正重置到的路线，排除指令回放、未选中的候选及历史检查点计数。
            index = self.family_ids[ids] * len(self.heights) + self.levels[ids]
            self.session_starts.view(-1).scatter_add_(0, index, torch.ones_like(index))
        if self.guided_trot is not None and self.enabled:
            self.guided_trot.reset(ids)
        self.hold_time[ids] = 0.
        self.route_segment[ids] = 0
        self.route_valid[ids] = True
        self.max_drift[ids] = 0.
        self.episode_start_pos_w[ids] = positions
        if self.v2:
            for values in (self.first_flight, self.second_flight, self.landing_seen, self.rear_first,
                           self.invalid, self.under_frames, self.low_frames, self.stalled, self.stall_clock,
                           self.stall_anchor, self.max_progress, self.strict_success):
                values[ids] = 0


    def finish(self, env, foot_ids, support, command, *, before=None, final=None):
        """检查真实位姿、支撑和足端。楼梯结束后四脚都需过出口前缘。"""
        robot = env.scene["robot"].data
        if self.flat_specialist:
            delta = robot.root_link_pos_w[:, :2] - self.episode_start_pos_w
            self.max_drift = torch.maximum(self.max_drift, delta[:, 1].abs())
            expected = command[:, 0] * 12.
            return ((env.episode_length_buf >= round(12./env.step_dt)) & (delta[:, 0] >= .8 * expected)
                    & (delta[:, 0] <= 1.2 * expected) & (self.max_drift <= .5))
        origins = env.scene.env_origins
        local = robot.root_link_pos_w - origins
        feet = robot.site_pos_w[:, foot_ids] - origins[:, None]
        contacts = env.scene["feet_ground_contact"].data.found.reshape(len(local), 4) > 0
        # 躯干稳定及至少两足接地连续 0.25 s，排除跨过终点时摔倒或腾空。
        upright = robot.projected_gravity_b[:, 2] < -.86
        standing = upright & (contacts.sum(-1) >= 2)
        flat_goal = (local[:, 0] >= FLAT_GOAL) & (local[:, 1].abs() <= 1.0)
        if self.v2:
            if self.v6:
                facing = torch.where(self.reverse, -1., 1.) * robot.heading_w.cos()
                self.invalid |= facing <= 0.
                self.invalid |= torch.where(self.reverse, command[:, 0] >= 0., command[:, 0] <= 0.)
            strict = self._complete_route(local, feet, support)
            stair_goal = self._mixed_goal(local, feet, support)
            reached = torch.where(self.family_ids >= 2, stair_goal, flat_goal) & upright & (support.sum(-1) >= 2)
            if self.v6:
                reached &= ~self.invalid
            self.hold_time = torch.where(reached, self.hold_time + env.step_dt, 0.)
            success = self.hold_time >= .20 - 1e-6
            # 严格审计只增加旧版逐级与走廊要求，与 V2 共用 15 cm 终点和 0.20 s 稳定时长。
            self.strict_success = success & strict & (self.family_ids >= 2)
            if self.v6:
                self.strict_success &= ~self.reverse | self.rear_first
            progress = robot.root_link_pos_w[:, 0] - self.episode_start_pos_w[:, 0]
            if self.guided_trot is not None and self.enabled:
                self.guided_trot.observe(before, final, support, local[:, 0], feet[:, :2, 0],
                                         self.segments[0, self.levels, 1, 0], self.segments[0, self.levels, -1, 0],
                                         self.family_ids, progress, env.step_dt)
            self.max_progress = torch.maximum(self.max_progress, progress)
            self._update_stall(env.episode_length_buf, command, env.step_dt)
            self.stalled &= ~success
            return success
        edge = APPROACH + COUNT * self.treads[self.levels]
        top = COUNT * self.rises[self.levels]
        on_landing = ((feet[..., 0] >= edge[:, None]) & (feet[..., 1].abs() <= HALF_WIDTH)
                      & (feet[..., 2] >= top[:, None] - .035)).all(-1)
        stair_goal = on_landing & (local[:, 2] >= top + .20)
        if self.two_flights:
            stair_goal = self._complete_route(local, feet, support)
        reached = torch.where(self.family_ids >= 2, stair_goal, flat_goal) & standing
        self.hold_time = torch.where(reached, self.hold_time + env.step_dt, 0.)
        return self.hold_time >= .25

    def _update_stall(self, steps, command, dt):
        from .a2_v6 import stall_step
        self.stall_anchor, self.stall_clock, self.stalled = stall_step(
            self.stall_anchor, self.stall_clock, self.max_progress, steps, command[:, 0], dt, reverse=self.v6)

    def _mixed_goal(self, local, feet, support):
        """双段都要获得真实顶面支撑，允许跨级。足端 site 位于半径 32 mm 的球心。"""
        segments = self.segments[(self.family_ids == 3).long(), self.levels]
        left, right, top = segments.unbind(-1)
        top = top - top[:, :1]
        x, y, z = feet.unbind(-1)
        over = (x[..., None] >= left[:, None]) & (x[..., None] < right[:, None])
        surface = (over * top[:, None]).sum(-1)
        inside = y.abs() <= HALF_WIDTH
        bottom = z - .032
        loaded = support & inside & ((bottom - surface).abs() <= .03)
        visited = over & loaded[..., None]
        if self.v6:
            # 首次踏上第一段时检查后足是否先落在第一级，后续落足不能补记。
            self.rear_first |= ~self.first_flight & visited[:, 2:, 1].any(-1)
        else:
            self.rear_first |= visited[:, 2:, 1].any(-1)
        if self.v4:
            mid = self.mid[self.levels, None]
            crossed = local[:, 0] >= left.gather(1, mid).squeeze(1)
            crossed &= ~self.has_landing[self.levels] | (local[:, 0] < right.gather(1, mid).squeeze(1))
            touched = visited.any(1)
            self.first_flight |= (touched & self.first_mask[self.levels]).any(1)
            self.landing_seen |= self.first_flight & crossed
            self.second_flight |= self.landing_seen & (touched & self.second_mask[self.levels]).any(1)
        else:
            mid = 1 + self.map.cfg.stair_flight_steps[0]
            self.first_flight |= visited[:, :, 1:mid].any(dim=(1, 2))
            self.landing_seen |= self.first_flight & (local[:, 0] >= left[:, mid]) & (local[:, 0] < right[:, mid])
            self.second_flight |= self.landing_seen & visited[:, :, mid + 1:-1].any(dim=(1, 2))
        under = (inside & over.any(-1) & (bottom < surface - .045) & support).any(-1)
        if self.v6:
            under &= self.family_ids >= 2
        self.under_frames = torch.where(under, self.under_frames + 1, 0)
        self.invalid |= self.under_frames >= 5
        all_over = (inside & (x >= left[:, -1:] + .15) & (bottom >= top[:, -1:] - .035)).all(-1)
        return self.second_flight & ~self.invalid & all_over & (local[:, 2] >= top[:, -1] + .2)

    def _complete_route(self, local, feet, support):
        """按顺序在接近区、每一级及中段平台获得真实承重，最后全脚越线。"""
        down = self.family_ids == 3
        segments = self.segments[down.long(), self.levels]
        rows = torch.arange(len(feet), device=self.device)
        index = self.route_segment
        left, right, top = segments[rows, index].unbind(-1)
        # feet/local 高度相对于出生点。下行从高平台出生。
        offset = segments[:, 0, 2]
        top = top - offset
        on_top = (feet[..., 2] - top[:, None]).abs() <= .045
        above_lane = feet[..., 1].abs() <= HALF_WIDTH
        lo = torch.where(index == 0, APPROACH*.45, left + .01)
        on_tread = (feet[..., 0] >= lo[:, None]) & (feet[..., 0] < right[:, None] - .01)
        # 中段及出口都需向前走，防止只擦到平台边缘。
        if self.v4:
            platform = self.has_landing[self.levels] & (index == self.mid[self.levels])
        else:
            platform = index == 1 + self.map.cfg.stair_flight_steps[0]
        on_tread &= ~platform[:, None] | (feet[..., 0] >= ((left+right)*.5)[:, None])
        visited = (support & on_top & above_lane & on_tread).any(-1)
        exit_index = segments.shape[1] - 1
        self.route_segment = (index + visited.long()).clamp_max(exit_index)
        if self.v4:
            # 短路线完成末级后直接检查出口，不要求在补齐段落脚。
            self.route_segment = torch.where(self.route_segment > self.last_tread[self.levels],
                                             exit_index, self.route_segment)
        in_stairs = ((local[:, 0] >= APPROACH) & (local[:, 0] <= segments[:, -1, 0]))
        foot_x = feet[..., 0, None]
        over_segment = (foot_x >= segments[:, None, :, 0]) & (foot_x < segments[:, None, :, 1])
        expected_z = (over_segment * segments[:, None, :, 2]).sum(-1) - offset[:, None]
        under = ((~above_lane | (feet[..., 2] < expected_z - .045)) & support).any(-1)
        self.route_valid &= ~(in_stairs & ((local[:, 1].abs() > .92) | under))
        # 审计仍检查逐级、板下和旧走廊，终点与实际重置边界一致。
        exit_x = segments[:, -1, 0] + (.15 if self.v2 else .35)
        exit_height = segments[:, -1, 2] - offset
        all_over = (above_lane & (feet[..., 0] >= exit_x[:, None])
                    & (feet[..., 2] >= exit_height[:, None] - .035)).all(-1)
        return (self.route_valid & (index == segments.shape[1] - 1) & all_over
                & (local[:, 2] >= exit_height + .2))

    def settle(self, ids, passed, failed):
        """记录所有完结回合；混合课程只用各方向当前高度的回合晋级。"""
        success = passed[ids]
        index = self.family_ids[ids] * len(self.heights) + self.levels[ids]
        self.attempted.scatter_add_(0, index, torch.ones_like(index))
        self.passed.scatter_add_(0, index, success.long())
        self.fallen.scatter_add_(0, index, failed[ids].long())
        if self.v2:
            self.last_stalled = self.stalled & ~failed & ~passed
            self.last_strict_success = self.strict_success & passed
            if self.sgs is not None and self.enabled and ids.numel():
                stairs = self.family_ids[ids] >= 2
                rows = ids[stairs]
                eligible = self.last_strict_success[rows]
                if self.guided_trot is not None and rows.numel():
                    eligible &= self.guided_trot.passed(rows, self.rises[self.levels[rows]],
                                                       self.family_ids[rows] == 3, paced=self.schedule.paced)
                self.sgs.record(index[stairs] - 2 * len(self.heights), eligible)
            self.last_rear_first = self.rear_first.clone()
            self.last_landing_seen = self.landing_seen.clone()
            self.failure_counts += (self.failure_reasons[:, ids] & failed[ids]).sum(-1)
            for total, flags in ((self.stall_count, self.last_stalled), (self.strict_count, self.last_strict_success),
                                 (self.rear_count, self.rear_first), (self.landing_count, self.landing_seen)):
                total.scatter_add_(0, index, flags[ids].long())
            self.progress_sum.scatter_add_(0, index, self.max_progress[ids])
            if self.enabled and not self.flat_specialist and ids.numel():
                self._advance_mixed(ids, passed, failed)
            return
        if self.enabled and not self.flat_specialist:
            frontier = self.frontier[ids]
            streak = self.streak[ids]
            streak = torch.where(self.stages[ids] == frontier,
                                 torch.where(success, streak.clamp_min(0) + 1, streak.clamp_max(0) - 1), streak)
            streak = torch.where(self.flat_control[ids], 0, streak)
            changed = streak.abs() >= 2
            self.frontier[ids] = (frontier + torch.where(changed, streak.sign(), 0)).clamp(0, (2 if self.two_flights else 1) * len(self.heights) + 2)
            self.streak[ids] = torch.where(changed, 0, streak)

    def metrics(self):
        attempts = self.attempted.view(len(self.map.family_names), -1).sum(1)
        passes = self.passed.view(len(self.map.family_names), -1).sum(1)
        falls = self.fallen.view(len(self.map.family_names), -1).sum(1)
        result = {"course/frontier": self.frontier.float().mean()}
        for i, name in enumerate(self.map.family_names):
            n = attempts[i]
            result[f"course/{name}_attempts"] = n
            result[f"course/{name}_success_rate"] = passes[i] / n.clamp_min(1)
            result[f"course/{name}_fall_rate"] = falls[i] / n.clamp_min(1)
        stairs = self.attempted.view(-1, len(self.heights))[2:]
        passed = self.passed.view(-1, len(self.heights))[2:]
        stair_attempts = (stairs * (self.rises == .20)).sum(1)
        stair_passes = (passed * (self.rises == .20)).sum(1)
        if self.v6:
            for key, values in (("attempts", stairs), ("passes", passed)):
                result["course/stairs_22cm_" + key] = (values * (self.rises == .22)).sum()
            result["course/stairs_22cm_success_rate"] = (
                result["course/stairs_22cm_passes"] / result["course/stairs_22cm_attempts"].clamp_min(1))
        result["course/stairs_20cm_attempts"] = stair_attempts.sum()
        result["course/stairs_20cm_success_rate"] = stair_passes.sum() / stair_attempts.sum().clamp_min(1)
        if self.two_flights and (not self.v2 or self.v4):
            for i, direction in enumerate(("up", "down")):
                result[f"course/stairs_20cm_{direction}_attempts"] = stair_attempts[i]
                result[f"course/stairs_20cm_{direction}_success_rate"] = stair_passes[i] / stair_attempts[i].clamp_min(1)
        if self.v2:
            result.update(self._mixed_metrics())
        return result

    def _mixed_metrics(self):
        n = self.attempted.sum().clamp_min(1)
        attempts = self.attempted.view(4, -1)[2:]
        passed = self.passed.view(4, -1)[2:]
        result = {
            "course/stalled_rate": self.stall_count.sum() / n,
            "course/strict_success_rate": self.strict_count.sum() / attempts.sum().clamp_min(1),
            "course/max_progress_m": self.progress_sum.sum() / n,
        }
        for name, total in zip(("tilt", "clearance", "lane"), self.failure_counts):
            result[f"course/{name}_failures"] = total
        rates = passed / attempts.clamp_min(1)
        for i, direction in enumerate(("up", "down")):
            result[f"course/{direction}_target_cm"] = self.rises[self.target_levels[i]] * 100.
            count = self.window_count[i].clamp_max(500)
            result[f"course/{direction}_window_count"] = count
            result[f"course/{direction}_window_success_rate"] = (self.window[i] > 0).sum() / count.clamp_min(1)
            result[f"course/{direction}_window_fall_rate"] = (self.window[i] < 0).sum() / count.clamp_min(1)
            for j, height in enumerate(self.heights):
                prefix = f"course/stairs_{round(height * 100)}cm_{direction}_"
                if self.v4 and height >= .20:
                    prefix += "x".join(map(str, self.layouts[j])) + "_"
                result[prefix + "attempts"] = attempts[i, j]
                result[prefix + "success_rate"] = rates[i, j]
        eight = 2 * len(self.heights) + self.heights.index(.08)
        total = self.attempted[eight].clamp_min(1)
        result["course/stairs_8cm_up_rear_first_rate"] = self.rear_count[eight] / total
        result["course/stairs_8cm_up_landing_rate"] = self.landing_count[eight] / total
        result["course/stairs_8cm_up_stalled_rate"] = self.stall_count[eight] / total
        result["course/stairs_8cm_up_max_progress_m"] = self.progress_sum[eight] / total
        return result

    def _persistent_fields(self):
        fields = ("frontier", "stages", "streak", "attempted", "passed", "fallen")
        if self.v2:
            fields += ("window", "window_count", "target_levels", "failure_counts", "stall_count",
                       "strict_count", "rear_count", "landing_count", "progress_sum")
        return fields

    def state_dict(self):
        extra = {"reverse_schedule": self.schedule.state_dict(), "reverse": self.reverse.clone()} if self.v6 else {}
        if self.sgs is not None:
            extra["sgs"] = (self.sgs.count.clone(), self.sgs.outcomes.clone())
            if self.guided_trot is not None:
                extra["sgs_criterion"] = "trot_v1"
        return {**super().state_dict(), **extra, "flat_specialist": self.flat_specialist,
                "flat_eval_streak": self.flat_eval_streak,
                **{key: getattr(self, key).clone() for key in self._persistent_fields()}}

    def load_state_dict(self, state):
        # 续训与播放允许调整环境数量；只映射逐环境字段，累计计数保持训练全量。
        rows = torch.arange(self.frontier.numel(), device=state["frontier"].device) % state["frontier"].numel()
        state = {**state, **{key: state[key][rows] for key in ("family_ids", "levels", "frontier", "stages", "streak")}}
        super().load_state_dict(state)
        if self.explore is not None:
            self.session_starts.zero_()
        if self.sgs is not None:
            # 旧快照的逐级通过不能当作合格 Trot。保留课程进度和全量统计，只重建短窗口。
            criterion = state.get("sgs_criterion")
            if criterion not in (None, "trot_v1"):
                raise ValueError(f"Unknown SGS criterion: {criterion}")
            if "sgs" in state and (self.guided_trot is None or criterion == "trot_v1"):
                self.sgs.count.copy_(state["sgs"][0])
                self.sgs.outcomes.copy_(state["sgs"][1])
            else:
                self.sgs.count.zero_()
                self.sgs.outcomes.zero_()
        if self.v6:
            old_rows = state["attempted"].numel() // len(self.map.family_names)
            extend = old_rows == 18 and len(self.heights) == 20
            new_course = self.schedule.paced and old_rows == 20
            if new_course:
                # 粗糙地难度也随行数变化，新版本从零记录各地形指标。
                for key in ("attempted", "passed", "fallen", "stall_count", "strict_count",
                            "rear_count", "landing_count", "progress_sum"):
                    state[key] = torch.zeros_like(getattr(self, key))
            if extend:
                # 每个地形族独立扩列，保持累计统计与原路线逐行对应。
                for key in ("attempted", "passed", "fallen", "stall_count", "strict_count",
                            "rear_count", "landing_count", "progress_sum"):
                    values = state[key].view(-1, old_rows)
                    state[key] = torch.nn.functional.pad(values, (0, 2)).flatten()
            self.schedule.load_state_dict(state["reverse_schedule"], extend=extend)
            self.reverse.copy_(state["reverse"][rows].to(self.device))
        if self.two_flights:
            self.flat_specialist = state["flat_specialist"]
            self.flat_eval_streak = state["flat_eval_streak"]
        for key in self._persistent_fields():
            getattr(self, key).copy_(state[key].to(self.device))
        if self.v6 and self.schedule.trot and (new_course or "trot" not in state["reverse_schedule"]):
            # 新旧级数不同，不能继承楼梯统计或同高度晋级窗口。
            self.window.zero_()
            self.window_count.zero_()
            self.failure_counts.zero_()
            if new_course:
                self.flat_eval_streak = 0
            for counter in (self.attempted, self.passed, self.fallen, self.stall_count, self.strict_count,
                            self.rear_count, self.landing_count, self.progress_sum):
                counter.view(4, -1)[2:].zero_()
        if self.v6 and (extend or self.schedule.posture):
            self._sync_reverse_targets()
            self.frontier[self.family_ids == 2] = 3 + 2 * self.target_levels[0]
            self.frontier[self.family_ids == 3] = 4 + 2 * self.target_levels[1]
