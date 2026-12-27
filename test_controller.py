"""Checks with known answers. Run: python -m unittest test_controller"""
import json
import unittest
from pathlib import Path

import numpy as np

from controller import Controller
from lane_detector import CAR_X, CAR_Y, Lane
from path_planner import RoadMemory, move

CONFIG = json.loads((Path(__file__).parent / "config.json").read_text())


def lane(bend=0.0, confidence=1.0):
    """A line that starts at the car; bend > 0 curves to the right."""
    ahead = np.arange(0, 250, 10.0)
    points = np.stack([CAR_X + bend * ahead ** 2, CAR_Y - ahead], 1)
    return Lane(confidence, "dashes", points, calibrated=True)


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.controller = Controller(json.loads(json.dumps(CONFIG)))

    def test_straight_right_left(self):
        straight = self.controller.update(lane(), 0)
        self.assertAlmostEqual(straight.wheel, 50)
        self.assertAlmostEqual(straight.speed, CONFIG["controller"]["speed_max"])
        right = Controller(CONFIG).update(lane(0.002), 0)
        left = Controller(CONFIG).update(lane(-0.002), 0)
        self.assertGreater(right.wheel, 55)
        # The same bend needs more wheel on the side with the larger turning circle
        cfg = CONFIG["controller"]
        self.assertAlmostEqual((right.wheel - 50) / (50 - left.wheel),
                               cfg["turning_diameter_right_cm"] / cfg["turning_diameter_left_cm"])
        self.assertLess(right.speed, straight.speed)

    def test_separate_steering_limits(self):
        config = json.loads(json.dumps(CONFIG))
        config["controller"].update(turning_diameter_left_cm=36.0, turning_diameter_right_cm=18.0)
        self.controller = Controller(config)
        left = self.controller.update(lane(-0.001), 0).wheel
        self.controller.last_seen = None
        right = self.controller.update(lane(0.001), 0).wheel
        self.assertAlmostEqual(50 - left, 2 * (right - 50), places=4)

    def test_low_confidence_is_slower(self):
        self.assertLess(self.controller.update(lane(confidence=0.6), 0).speed,
                        CONFIG["controller"]["speed_max"])

    def test_no_detection_holds_then_stops(self):
        last = self.controller.update(lane(0.002), 1.0)
        lost = Lane()
        held = self.controller.update(lost, 1.4)
        self.assertEqual((held.wheel, held.state), (last.wheel, "holding"))
        self.assertLessEqual(held.speed, CONFIG["controller"]["speed_min"])
        stopped = self.controller.update(lost, 1.5)
        self.assertEqual((stopped.wheel, stopped.speed), (last.wheel, 0))
        self.assertEqual(self.controller.update(lane(), 1.6).state, "driving")

    def test_does_not_move_before_calibration(self):
        self.assertEqual(self.controller.update(Lane(), 0).speed, 0)

    def drive(self, picture, seconds=2.0, wheel=None, **settings):
        """The same picture again and again; the car is told to drive at 15%."""
        config = json.loads(json.dumps(CONFIG))
        config["controller"].update(settings)
        controller = Controller(config)
        for i in range(int(seconds * 25)):
            command = controller.update(picture, i / 25)
            controller.sent(i / 25, command.wheel if wheel is None else wheel, 15)
        return controller, command

    def test_delay_compensation(self):
        """Full right for 0.4 s at 7 cm/s: 2.8 cm along the circle."""
        controller, _ = self.drive(lane(), wheel=100, use_offset_learning=False)
        right, ahead, angle = controller._motion(1.96 - 0.4 + 0.04, 2.0)
        radius = CONFIG["controller"]["turning_diameter_right_cm"] / 2 * CONFIG["controller"]["turning_margin"]
        self.assertAlmostEqual(angle, 2.8 / radius, places=3)
        self.assertGreater(right, 0)
        self.assertLess(ahead, 2.8)
        # The car is already turning right, so it must steer back to the left
        for planning in (True, False):
            with_it = self.drive(lane(), wheel=100, use_path_planning=planning)[1]
            without = self.drive(lane(), wheel=100, use_path_planning=planning, use_delay_compensation=False)[1]
            self.assertLess(with_it.wheel, without.wheel - 5)

    def test_offset_learning(self):
        beside = lane()
        beside.center[:, 0] += 10               # the line is to the right of the car
        learned = lambda **settings: self.drive(beside, 60, **settings)[0].wheel_offset
        self.assertAlmostEqual(learned(), CONFIG["controller"]["learn_max_wheel"])      # limited
        self.assertEqual(learned(use_offset_learning=False), 0)
        self.assertEqual(self.drive(lane(0.004), 5)[0].wheel_offset, 0)                 # not in a corner
        beside.confidence = 0.6
        self.assertEqual(learned(), 0)                                                  # not when unsure
        beside.confidence = 1.0
        controller, _ = self.drive(beside, 5)
        controller.new_run()
        self.assertEqual(controller.wheel_offset, 0)

    def test_inner_side(self):
        bent = lane(0.008)
        with_it = self.drive(bent, 0.04, use_path_planning=False, use_inner_side=True)[1]
        without = self.drive(bent, 0.04, use_path_planning=False, use_inner_side=False)[1]
        self.assertGreater(with_it.target[0], without.target[0])

    def test_plan_stays_near_a_straight_line(self):
        _, command = self.drive(lane(), use_path_planning=True)
        self.assertAlmostEqual(command.wheel, 50, delta=3)
        self.assertLess(np.abs(command.path[:, 0] - CAR_X).max(), 5)

    def test_road_memory(self):
        """A short new line is joined to the remembered road, at both ends."""
        memory = RoadMemory(CONFIG["controller"])
        road = np.stack([np.zeros(100), np.arange(0, 25, 0.25)], 1)
        memory.update(road, (0, 0, 0), 0.0)
        joined = memory.update(road[:40], (0, 2.0, 0), 0.1)
        self.assertAlmostEqual(joined[0, 1], -2)
        self.assertAlmostEqual(joined[-1, 1], 22.75)
        self.assertLess(np.abs(np.diff(joined[:, 1])).max(), 0.6)
        self.assertEqual(memory.update(None, (0, 0, 0), 0.2).shape, joined.shape)
        self.assertIsNone(memory.update(None, (0, 0, 0), 5.0))                          # forgotten
        np.testing.assert_allclose(move(np.array([[1.0, 0]]), (0, 0, np.pi / 2)), [[0, 1]], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
