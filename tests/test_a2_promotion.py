# Copyright (c) 2026-2027 zh
"""晋级依赖干净上行与受控下行，步态严格性留在终验。"""
import unittest

from src.tasks.locomotion.go2_supermimic.mdp.a2_v6 import ReverseSchedule
from src.tasks.locomotion.go2_supermimic.rl.training import _promotion_counts


class PromotionTest(unittest.TestCase):
    def setUp(self):
        self.report = dict(counts=[[32, 32], [27, 26]], results=[
            dict(trot_pass=24, front_posture_passed=True, clean_controlled=31),
            dict(trot_pass=0, front_posture_passed=True, clean_controlled=26),
            dict(trot_pass=0), dict(trot_pass=2)])

    def test_trot_does_not_block_promotion(self):
        schedule = ReverseSchedule("cpu", 25, posture=True, trot=True)
        counts = _promotion_counts(self.report)
        self.assertEqual(counts, [[31, 26], [27, 26]])
        schedule.update(counts)
        self.assertEqual(schedule.stage, [0, 0])
        schedule.update(counts)
        self.assertEqual(schedule.stage, [1, 1])
        self.assertEqual(self.report["results"][1]["trot_pass"], 0)

    def test_posture_clean_contact_and_descent_control(self):
        self.report["results"][0]["front_posture_passed"] = False
        self.report["results"][1]["clean_controlled"] = 25
        self.report["counts"][1][1] = 25
        counts = _promotion_counts(self.report)
        self.assertEqual(counts, [[0, 25], [27, 25]])
        schedule = ReverseSchedule("cpu", 25, posture=True, trot=True)
        for _ in range(5):
            schedule.update(counts)
        self.assertEqual(schedule.stage, [0, 0])
