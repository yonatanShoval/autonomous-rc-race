"""Lap memory, movement, recovery and the backward command. Run: python -m unittest test_laps_recovery"""
import json
import unittest
from pathlib import Path

import numpy as np

import race
from car_link import check_config, load_car_config, throttle_byte
from lap_memory import LapMemory
from motion import add, to_map
from recovery import Recovery, ReversePlan

CONFIG = json.loads((Path(__file__).parent / "config.json").read_text())
CFG = CONFIG["controller"]


def road_direction(s, length=300.0):
    """A closed road with four different bends, one full turn to the right."""
    s = s % length
    return sum(turn / (1 + np.exp(-(s - at) / 3)) for at, turn in ((60, 2.5), (110, -1.2), (170, 2.0), (240, 2.983185)))


class LapMemoryTest(unittest.TestCase):
    def drive(self, laps, offset, scale=1.0, stop_seeing=None):
        memory, length, time = LapMemory(CFG, 5.25), 300.0, 0.0
        for way in np.arange(0, laps * length, 0.4):
            time += 0.04
            lost = stop_seeing and stop_seeing[0] < way < stop_seeing[1]
            direction = road_direction(way) + 2 * np.pi * (way // length)
            memory.update(time, way * scale, None if lost else direction, None if lost else offset(way % length), 50, 15)
        return memory

    def test_lap_length_and_place(self):
        memory = self.drive(2.5, lambda s: 0.0, scale=1.03)
        self.assertAlmostEqual(memory.length, 309, delta=4)
        self.assertEqual(len(memory.laps), 2)
        self.assertAlmostEqual(memory.place, 154, delta=5)
        self.assertAlmostEqual(memory.laps[1]["time"], 30, delta=1)

    def test_corrects_to_the_other_side_with_limits(self):
        wide = lambda s: 3.0 if 140 < s < 180 else 0.0
        memory = self.drive(1.5, wide)
        self.assertLess(memory.shift.min(), -0.5)
        self.assertGreaterEqual(memory.shift.min(), -CFG["lap_shift_step_cm"] - 1e-6)
        self.assertGreater(np.abs(memory.shift[230:280]).max(), -1)
        self.assertLess(np.abs(memory.shift[10:100]).max(), 0.1)
        many = self.drive(8.5, wide)
        self.assertGreaterEqual(many.shift.min(), -CFG["lap_shift_max_cm"] - 1e-6)

    def test_nothing_is_learned_outside_the_road(self):
        memory = self.drive(1.5, lambda s: 7.0 if 140 < s < 180 else 0.0)
        self.assertLess(np.abs(memory.shift).max(), 0.1)
        self.assertLess(memory.faster[150], 0)          # but slower there
        self.assertEqual(memory.laps[0]["left"], 1)

    def test_faster_only_where_clean(self):
        memory = self.drive(1.5, lambda s: 4.0 if s < 40 else 0.0)
        self.assertLess(memory.faster[20], 0)
        self.assertGreater(memory.faster[195:215].max(), 0)
        memory.new_run()
        self.assertIsNone(memory.length)
        self.assertEqual(memory.speed(), CFG["lap_careful_speed"])


class RecoveryTest(unittest.TestCase):
    def test_short_and_limited(self):
        recovery = Recovery(CFG)
        recovery.start(0.0, 1, 0.0)
        way, backward, times = 0.0, 0.0, 0.0
        for i in range(400):
            wheel, speed = recovery.update(False, i / 25, way, None)
            if speed < 0:
                self.assertEqual(wheel, 0)              # the front turns to the right, to the road
                way -= 1.0
            times = i / 25
            if recovery.gave_up:
                break
        self.assertTrue(recovery.gave_up)
        self.assertLessEqual(times, CFG["recovery_max_s"] + 0.1)

    def test_ends_when_the_road_is_seen(self):
        recovery = Recovery(CFG)
        recovery.start(0.0, -1, 0.0)
        results = [recovery.update(True, i / 25, 0.0, None) for i in range(CFG["recovery_sure_frames"])]
        self.assertIsNone(results[-1])
        self.assertFalse(recovery.active)

    def test_planned_reverse(self):
        plan = ReversePlan(CFG, 5.25, lambda right: 13.5)
        straight = np.stack([np.zeros(40), np.arange(-14, 26.0)], 1)
        self.assertIsNone(plan.plan(straight, (0, 0, 0)))
        # a U-turn with a radius of 7 cm that begins 3 cm ahead
        a = np.linspace(0, np.pi, 30)
        bend = np.r_[np.stack([np.zeros(18), np.arange(-15, 3.0)], 1), np.stack([7 - 7 * np.cos(a), 3 + 7 * np.sin(a)], 1)]
        found = plan.plan(bend, (-1.5, 3, 0))
        self.assertIsNotNone(found)
        self.assertLess(found[0], 50)                   # opposite to the bend
        self.assertLessEqual(found[1], CFG["reverse_max_cm"])


class OtherTest(unittest.TestCase):
    def test_places(self):
        place = add(add((0, 0, 0), (0, 5, np.pi / 2)), (0, 3, 0))
        np.testing.assert_allclose(place, (3, 5, np.pi / 2), atol=1e-9)
        np.testing.assert_allclose(to_map([[0.0, 1.0]], place), [[4, 5]], atol=1e-9)

    def test_backward_needs_permission(self):
        cfg = load_car_config()
        self.assertEqual(throttle_byte(-30, cfg), 128)
        cfg["reverse_max_percent"] = 35
        check_config(cfg)
        self.assertLess(throttle_byte(-1, cfg), 128)
        self.assertEqual(throttle_byte(-100, cfg), throttle_byte(-35, cfg))
        cfg["throttle_reverse_lowest"] = 140
        self.assertRaises(ValueError, check_config, cfg)

    def test_methods(self):
        for base, look_ahead in (("old", 14), ("new", CFG["look_ahead_cm"])):
            config = json.loads(json.dumps(CONFIG))
            race.choose_method(config, "memory", base, ["use_turn_power=1", "lap_gain=0.3"])
            self.assertEqual(config["controller"]["look_ahead_cm"], look_ahead)
            self.assertTrue(config["controller"]["use_lap_memory"] and config["controller"]["use_recovery"])
            self.assertIs(config["controller"]["use_turn_power"], True)
        self.assertRaises(ValueError, race.choose_method, config, "new", "new", ["nothing=1"])


if __name__ == "__main__":
    unittest.main()
