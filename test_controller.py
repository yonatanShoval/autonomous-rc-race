"""Checks with known answers. Run: python -m unittest test_controller"""
import json
import unittest
from pathlib import Path

import numpy as np

from controller import Controller
from lane_detector import CAR_X, CAR_Y, Lane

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
        self.assertGreater(right.wheel, 54)
        self.assertAlmostEqual(right.wheel - 50, 50 - left.wheel, places=2)
        self.assertLess(right.speed, straight.speed)

    def test_separate_steering_limits(self):
        self.controller.cfg["turning_diameter_left_cm"] = 36.0
        self.controller.cfg["turning_diameter_right_cm"] = 18.0
        left = self.controller.update(lane(-0.003), 0).wheel
        self.controller.last_seen, self.controller.wheel = None, 50.0
        right = self.controller.update(lane(0.003), 0).wheel
        self.assertGreater(50 - left, right - 50)       # the weaker side needs more wheel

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


if __name__ == "__main__":
    unittest.main()
