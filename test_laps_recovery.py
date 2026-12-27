"""Lap memory, speed control, movement, recovery and the backward command. Run: python -m unittest test_laps_recovery"""
import json
import unittest
from pathlib import Path

import numpy as np

import race
from car_link import check_config, load_car_config, throttle_byte
from controller import Controller
from lap_memory import LapMemory
from motion import add, to_map
from recovery import Recovery, ReversePlan
from speed_control import SpeedControl
from turning_circle import TurningCircle

CONFIG = json.loads((Path(__file__).parent / "config.json").read_text())
CFG = CONFIG["controller"]


def road_direction(s, length=300.0):
    """A closed road with four different bends, one full turn to the right."""
    s = s % length
    return sum(turn / (1 + np.exp(-(s - at) / 3)) for at, turn in ((60, 2.5), (110, -1.2), (170, 2.0), (240, 2.983185)))


class LapMemoryTest(unittest.TestCase):
    def drive(self, laps, offset, scale=1.0, back_at=None):
        """back_at: at this cm the car drives 10 cm back, and then on."""
        memory, length, time = LapMemory(CFG, 5.25), 300.0, 0.0
        ways = np.arange(0, laps * length, 0.4)
        if back_at:
            i = int(back_at / 0.4)
            ways = np.r_[ways[:i], ways[i - 25:i][::-1], ways[i - 25:]]
        for way in ways:
            time += 0.04
            direction = road_direction(way) + 2 * np.pi * (way // length)
            # a round road: every lap ends at the same place
            x, y = 48 * np.cos(2 * np.pi * way / length), 48 * np.sin(2 * np.pi * way / length)
            memory.update(time, way * scale, (x, y, direction), offset(way % length), 15)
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

    def test_driving_back_is_counted_backward(self):
        memory = self.drive(2.5, lambda s: 0.0, back_at=200)
        self.assertAlmostEqual(memory.length, 300, delta=4)
        self.assertEqual(len(memory.laps), 2)

    def test_no_direction_is_learned_outside_the_road(self):
        memory = self.drive(1.5, lambda s: 8.0 if 140 < s < 180 else 0.0)
        self.assertLess(np.abs(memory.shift).max(), 0.1)
        self.assertLess(memory.pace[150], 1)            # but slower there
        self.assertEqual(memory.laps[0]["left"], 1)

    def test_faster_only_where_clean(self):
        memory = self.drive(1.5, lambda s: 4.0 if s < 40 else 0.0)
        self.assertLess(memory.pace[20], 1)
        self.assertGreater(memory.pace[195:215].min(), 1)
        memory.new_run()
        self.assertIsNone(memory.length)
        self.assertEqual(memory.speed_factor(), 1)


class SpeedControlTest(unittest.TestCase):
    def final_speed(self, strength, target, sharp=0.0):
        """A car whose motor gives `strength` times the speed of the table, with the real delay."""
        control, real, sent, seen = SpeedControl(CFG), 0.0, [0.0] * 12, [0.0] * 5
        speeds = []
        for _ in range(250):
            control.measure(seen[-5], sent[-12], sharp, 0.04)
            sent.append(control.drive(target, seen[-5], sharp, 0.04, 60))
            goal = strength * np.interp(sent[-5], control.percent, control.cm_s)
            real += (goal - real) * (1 - np.exp(-0.04 / 0.2))
            seen.append(real)
            speeds.append(real)
        return np.mean(speeds[-75:]), np.ptp(speeds[-75:])

    def test_every_car_reaches_the_target(self):
        for strength in (0.4, 1.0, 2.5):
            for target, sharp in ((14, 0.0), (8, 1.0)):
                mean, change = self.final_speed(strength, target, sharp)
                self.assertAlmostEqual(mean, target, delta=0.15 * target)
                self.assertLess(change, 0.4 * target)

    def test_keeps_the_power_when_not_measured(self):
        control = SpeedControl(CFG)
        for _ in range(50):
            control.measure(6.0, 15, 0.0, 0.04)
            before = control.drive(14, 6.0, 0.0, 0.04, 60)
        control.measure(None, 15, 0.0, 0.04)
        self.assertAlmostEqual(control.drive(14, None, 0.0, 0.04, 60), before, delta=0.5)

    def test_brakes_before_a_bend(self):
        control = SpeedControl(CFG)
        control.turned = 9.0
        away = np.arange(40.0)
        goal = lambda at, speed: control.for_road(away, np.where(away > at, 0.1, 0.0), 1.0, speed, seen_end=False)
        self.assertAlmostEqual(goal(39, 10), CFG["target_straight_cm_s"], delta=0.1)
        self.assertAlmostEqual(goal(0, 10), CFG["target_bend_cm_s"], delta=0.1)
        self.assertLess(goal(8, 25), goal(8, 10))       # a faster car brakes earlier


class TurningCircleTest(unittest.TestCase):
    def test_learns_each_side_and_keeps_the_limits(self):
        cfg = {**CFG, "turning_diameter_right_cm": 27.0, "turning_diameter_left_cm": 27.0}
        for real, expected in ((20, 20), (32, 32), (50, 38)):
            for side in (1, -1):
                circle, noise = TurningCircle(cfg), np.random.default_rng(1)
                for _ in range(400):
                    way = 0.3
                    turn = side * 0.9 * way * 2 / real * cfg["circle_video_turns"] * (1 + 0.1 * noise.normal())
                    circle.update((0.0, way, turn), True, 0.9 * side, True)
                self.assertAlmostEqual(circle.diameter[side > 0], expected, delta=1.5)
                self.assertEqual(circle.diameter[side < 0], 27.0)       # the other side is not touched
                before = dict(circle.diameter)
                for _ in range(100):                                    # not reliable: nothing changes
                    circle.update((0.0, 0.3, 0.2 * side), False, 0.9 * side, True)
                    circle.update((0.0, -0.3, 0.2 * side), True, 0.9 * side, True)
                self.assertEqual(circle.diameter, before)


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
        self.assertIsNone(plan.plan(straight, (0, 0, 0), (0, 0, 0), 1))
        # a U-turn with a radius of 7 cm that begins 3 cm ahead, to the right and to the left
        a = np.linspace(0, np.pi, 30)
        for side in (1, -1):
            bend = np.r_[np.stack([np.zeros(18), np.arange(-15, 3.0)], 1),
                         np.stack([side * (7 - 7 * np.cos(a)), 3 + 7 * np.sin(a)], 1)]
            here = (-1.5 * side, 3, 0)
            wheel, cm = plan.plan(bend, here, here, side)
            self.assertGreater((50 - wheel) * side, 0)      # opposite to the bend
            self.assertLessEqual(cm, CFG["reverse_max_cm"])

    def test_every_reverse_turns_the_front_into_the_next_bend(self):
        for side in (1, -1):
            controller = Controller(CONFIG)
            way = np.arange(0, 40, 0.5)
            angle = side * np.maximum(way - 25, 0) / 8
            controller.road = np.stack([np.cumsum(np.sin(angle)), np.cumsum(np.cos(angle)) - 15 / 0.5], 1) * 0.5
            self.assertEqual(controller._next_bend(), side)
            # The recovery too, on whichever side of the line the car is (162.1 s on 25.12.)
            for offset in (-2, 2):
                recovery = Recovery(CFG)
                recovery.start(0.0, controller._next_bend() or -offset, 0.0)
                wheel, speed = recovery.update(False, 0.04, 0.0, None)
                self.assertLess(speed, 0)
                self.assertGreater((50 - wheel) * side, 0)

    def test_quick_reverse_is_one_move_under_one_second(self):
        for wheel in (0.0, 100.0):
            recovery = Recovery(CFG)
            recovery.start(0.0, 1, 0.0, (wheel, 6.0), 10.0)
            moves = []
            for i in range(60):
                move = recovery.update(True, i / 50, 0.0, None)
                if move is None:
                    break
                moves.append(move)
            self.assertLess(len(moves) / 50, 1.0)
            self.assertNotIn(0.0, [speed for _, speed in moves])        # it never waits
            self.assertEqual(moves[0], (100 - wheel, -CFG["recovery_back_percent"]))    # still rolls forward
            self.assertIn((wheel, -CFG["recovery_back_percent"]), moves)
            self.assertEqual(moves[-1], (100 - wheel, CFG["reverse_push_percent"]))     # ready for the bend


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
