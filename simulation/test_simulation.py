"""Checks with known answers. Run: python -m unittest discover simulation"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from car_model import Car
from simulator import Simulator, load_config
from track import Referee, Track

DT = 0.005


def make_car(x=0.0, y=0.0, heading=0.0, **changes):
    cfg = load_config()
    return Car({**cfg["car"], **changes}, cfg["delay"], x, y, heading)


class CarTest(unittest.TestCase):
    def circle(self, wheel):
        car = make_car(turning_diameter_left_cm=20.0, turning_diameter_right_cm=30.0)
        car.command(wheel, 50)
        ys, start = [], None
        for _ in range(6000):
            car.update(DT)
            if car.time > 2:                      # steering has settled
                start = car.heading if start is None else start
                ys.append(car.y)
                if abs(car.heading - start) > 2 * math.pi:
                    break
        return max(ys) - min(ys), car.heading

    def test_separate_turning_limits(self):
        right, heading_right = self.circle(100)
        left, heading_left = self.circle(0)
        self.assertAlmostEqual(right, 30, delta=0.1)
        self.assertAlmostEqual(left, 20, delta=0.1)
        self.assertGreater(heading_right, 0)
        self.assertLess(heading_left, 0)

    def test_wheel_50_is_straight(self):
        car = make_car()
        car.command(50, 40)
        for _ in range(400):
            car.update(DT)
        self.assertGreater(car.x, 10)
        self.assertAlmostEqual(car.y, 0)

    def test_command_delay(self):
        car = make_car()
        car.command(50, 100)
        while car.time < car.command_delay - DT / 2:
            car.update(DT)
        self.assertEqual(car.x, 0)
        for _ in range(4):
            car.update(DT)
        self.assertGreater(car.x, 0)


class RaceTest(unittest.TestCase):
    def follow(self, name, laps):
        """Follow the true center line with a small turning circle."""
        cfg = load_config()
        track = Track(name, cfg["tracks"][name])
        car = make_car(*track.pose_at(-6), turning_diameter_left_cm=8.0,
                       turning_diameter_right_cm=8.0)
        car.command_delay = 0
        referee = Referee(track, cfg["rules"], *car.body_center())
        while len(referee.laps) < laps and car.time < 60:
            tx, ty, _ = track.pose_at(referee.s + 5)
            error = math.atan2(ty - car.y, tx - car.x) - car.heading
            error = (error + math.pi) % (2 * math.pi) - math.pi
            car.command(50 + 80 * error, 40)
            car.update(DT)
            referee.update(car, DT)
        return track, car, referee

    def test_laps_and_times(self):
        for name in ("board1", "board2", "board3"):
            with self.subTest(name):
                track, _, referee = self.follow(name, 2)
                self.assertEqual([clean for _, clean in referee.laps], [True, True])
                expected = track.length / 24              # 40% of 60 cm/s
                self.assertAlmostEqual(referee.laps[1][0], expected, delta=0.08 * expected)
                self.assertLess(referee.offset_max, 2.5)

    def test_off_track_and_side(self):
        cfg = load_config()
        track = Track("board1", cfg["tracks"]["board1"])
        x, y, heading = track.pose_at(20)
        right = (-math.sin(heading), math.cos(heading))
        for shift, one, whole in ((3, False, False), (6, True, False), (9, True, True)):
            car = make_car(x + shift * right[0], y + shift * right[1], heading)
            referee = Referee(track, cfg["rules"], *car.body_center())
            referee.update(car, DT)
            self.assertAlmostEqual(referee.offset, shift, delta=0.3)
            self.assertEqual(referee.out, {"one_wheel": one, "whole_car": whole})

    def test_beyond_the_edge_line_is_off_track(self):
        track = Track("board1", load_config()["tracks"]["board1"])
        x, y, heading = track.pose_at(20)
        s, _ = track.locate(x, y)
        right = (-math.sin(heading), math.cos(heading))
        for shift, inside in ((-4, True), (4, True), (-8, False), (8, False)):
            self.assertEqual(track.on_road(x + shift * right[0], y + shift * right[1], s), inside)


class SimulatorTest(unittest.TestCase):
    def test_frame_and_video_delay(self):
        for name in ("board1", "board2", "board3"):
            sim = Simulator(name)
            for _ in range(15):
                frame = sim.step(50, 60)
            self.assertEqual(frame.shape, (478, 848, 3))
            behind = sim.car.time - sim.history[0][0]
            self.assertAlmostEqual(behind, sim.cfg["delay"]["video_s"], delta=0.006)


if __name__ == "__main__":
    unittest.main()
