# Copyright (c) 2026-2027 zh
"""验证 TGI 与 25 行倒退课程共存，固定评估不能混入训练统计。"""
import unittest
from types import SimpleNamespace

import torch

import test_a2_v6_course as v6
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import KNEES, LEG_CONTACT_FORCE, VELOCITY_HEADING


def paced(tgi=True, n=4096):
    cfg = v6.course(8, posture=True).map.cfg
    cfg.core_rows, cfg.trot_course, cfg.tgi = 25, True, tgi
    return v6.v4.A2CourseCurriculum(v6.v4.A2CourseMap(cfg), n)


class TGICourseTests(unittest.TestCase):
    def test_all_stages_and_retreat(self):
        c = paced()
        self.assertEqual(int(c.explore.sum()), 22)
        self.assertEqual(c.long20, 13)
        c.sgs.count.fill_(16)
        c.sgs.outcomes[4, :13] = 1
        last = len(c.schedule.paths[0]) - 1
        for i in range(last + 1):
            c.schedule.stage = [i, last - i]
            for highest in (c.schedule.stage, [last, last]):
                c.schedule.highest = highest
                c.schedule.refresh()
                prior = c.schedule.cdf.clone()
                cdf = c.sgs.distribution(prior, explore=c.explore)
                mass = torch.diff(cdf, prepend=torch.zeros(2, 1))
                base = torch.diff(prior, prepend=torch.zeros(2, 1))
                self.assertTrue((mass >= .5 * base + .25 / 22 * c.explore - 1e-6).all())
                self.assertTrue((mass[(base == 0) & ~c.explore] == 0).all())
                self.assertTrue((cdf[:, -1] == 1).all())
                self.assertTrue(torch.equal(prior, c.schedule.cdf))

    def test_reset_resume_and_fixed_eval(self):
        c = paced()
        ids = torch.arange(4096)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27)
            c.sample(ids)
        c.reset(ids, torch.zeros(4096, 2))
        self.assertEqual(int(c.session_starts.sum()), len(ids))
        self.assertTrue((c.session_starts[2:, c.explore] > 0).all())
        self.assertTrue((c.session_starts[2:, ~c.explore] == 0).all())
        stairs = c.family_ids >= 2
        self.assertTrue(torch.equal(c.reverse[stairs], c.family_ids[stairs] == 3))
        c.sgs.count[4] = 7
        other = paced()
        other.load_state_dict(c.state_dict())
        self.assertEqual(int(other.sgs.count[4]), 7)
        self.assertFalse(other.session_starts.any())
        other.reset(ids[:3], torch.zeros(3, 2))
        other.set_route(3, 13)
        other.sample(ids)
        other.reset(ids, torch.zeros(4096, 2))
        self.assertTrue((other.levels == 13).all() and other.reverse.all())
        self.assertEqual(int(other.session_starts.sum()), 3)

    def test_legacy_stays_locked(self):
        c = paced(False)
        c.sample(torch.arange(4096))
        self.assertTrue((c.levels[c.family_ids >= 2] == 4).all())


    def test_migrate_strict_only_sgs(self):
        c = paced(n=8)
        c.sgs.count.fill_(16)
        c.sgs.outcomes.fill_(1.)
        c.attempted[54] = 101
        state = c.state_dict()
        del state["sgs_criterion"]
        c.load_state_dict(state)
        self.assertEqual(int(c.attempted[54]), 101)
        self.assertFalse(c.sgs.count.any())
        self.assertFalse(c.sgs.outcomes.any())
        self.assertEqual(c.state_dict()["sgs_criterion"], "trot_v1")

    def test_only_controlled_trot_enters_success_window(self):
        # 同一条 40 级路线模拟合格交接、碰腿、过快、低前膝、非对角、跳级、合格倒退和下坠。
        c = paced(n=8)
        c.levels.fill_(13)
        c.family_ids[:] = torch.tensor([2] * 6 + [3] * 2)
        ids = torch.arange(8)
        c.reset(ids, torch.zeros(8, 2))
        speed = torch.where(c.family_ids == 2, .2, -.2)
        before = SimpleNamespace(memory=torch.zeros(8, 4), command=speed[:, None])
        physical = torch.zeros(8, 125)
        physical[:, KNEES].view(8, 4, 3)[:, :2, 2] = .12
        physical[3, KNEES] = 0
        physical[:, VELOCITY_HEADING.start] = speed
        starts = c.segments[0, c.levels, 1, 0]
        exits = c.segments[0, c.levels, -1, 0]
        support = torch.ones(8, 4, dtype=torch.bool)
        for t in range(160):
            support.fill_(True)
            if t % 20 < 16:
                support[:, (0, 3) if t % 40 < 20 else (1, 2)] = False
            support[4] = True
            physical[1, LEG_CONTACT_FORCE] = 1. if t == 4 else 0.
            physical[2, VELOCITY_HEADING.start] = 1.1 if t == 5 else .2
            physical[7, VELOCITY_HEADING.stop - 1] = -1.1 if t == 7 else 0.
            final = SimpleNamespace(memory=support.clone(), physical=physical)
            c.guided_trot.observe(before, final, support, starts, starts[:, None].expand(-1, 2),
                                  starts, exits, c.family_ids, speed.abs() * (t + 1) * .02, .02)
            before.memory = final.memory
        c.strict_success.fill_(True)
        c.strict_success[5] = False
        c.settle(ids, torch.ones(8, dtype=torch.bool), torch.zeros(8, dtype=torch.bool))
        self.assertEqual(c.sgs.outcomes[13, :6].tolist(), [1., 0., 0., 0., 0., 0.])
        self.assertEqual(c.sgs.outcomes[38, :2].tolist(), [1., 0.])
        self.assertEqual(int(c.strict_count.sum()), 7)
        self.assertEqual(int(c.sgs.count.sum()), 8)
        c.reset(ids[1:3], torch.zeros(2, 2))
        self.assertFalse(c.guided_trot.rejected[1:3].any())
        self.assertFalse(c.guided_trot.events[1:3].any())
        self.assertFalse(c.guided_trot.counts[:, 1:3].any())
        self.assertEqual(int(c.guided_trot.ticks[0]), 160)
        self.assertTrue(c.guided_trot.rejected[7])
