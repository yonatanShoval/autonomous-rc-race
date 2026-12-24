"""Turns the detected lane into Wheel % and Speed %.

Pure pursuit: choose a point on the center line a little ahead, and steer along
the circle that passes through the car and that point.

  curvature = 2 * sideways / distance^2      (1 / radius of that circle)

Wheel % is this curvature divided by the sharpest curvature the car can make,
which is measured separately for left and right. Lengths are in cm.
"""
from dataclasses import dataclass

import numpy as np

from lane_detector import CAR_X, CAR_Y, ROAD


@dataclass
class Command:
    wheel: float = 50.0         # 50 = straight, above 50 = right
    speed: float = 0.0
    state: str = "calibrating"  # calibrating / driving / holding / stopped
    target: tuple = None        # the point we steer to, in bird's-eye pixels


class Controller:
    def __init__(self, config):
        self.cfg = config["controller"]
        self.min_confidence = config["detector"]["min_confidence"]
        self.cm = config["track"]["road_width_cm"] / ROAD    # cm in one bird's-eye pixel
        self.wheel, self.speed = 50.0, 0.0
        self.last_seen = None       # time of the last reliable detection
        self.last_time = 0.0        # time of the last frame

    def update(self, lane, time):
        """One command per frame. `time` is in seconds."""
        command = self._decide(lane, time)
        self.last_time = time
        return command

    def _decide(self, lane, time):
        if lane.calibrated and lane.center is not None and lane.confidence >= self.min_confidence:
            target = self._target(lane.center)
            wheel = self._steer(target)
            if self.last_seen is not None:      # one bad frame must not jerk the wheel
                wheel = self.wheel + self.cfg["wheel_new_share"] * (wheel - self.wheel)
                most = self.cfg["wheel_change_per_s"] * min(time - self.last_time, 0.1)
                wheel = float(np.clip(wheel, self.wheel - most, self.wheel + most))
            self.wheel, self.last_seen = wheel, time
            self.speed = self._choose_speed(lane.confidence)
            return Command(self.wheel, self.speed, "driving", target)
        if self.last_seen is None:
            return Command()
        # No reliable lane: keep the wheel, slow down, stop after a short time
        if time - self.last_seen >= self.cfg["stop_after_s"] - 1e-6:
            return Command(self.wheel, 0.0, "stopped")
        return Command(self.wheel, min(self.speed, self.cfg["speed_min"]), "holding")

    def _target(self, center):
        """The point of the center line at the look-ahead distance from the rear axle."""
        axle_y = CAR_Y + self.cfg["camera_to_rear_axle_cm"] / self.cm
        fine = np.concatenate([np.linspace(p, q, 5)[:-1] for p, q in zip(center[:-1], center[1:])]
                              + [center[-1:]])
        distance = np.hypot(fine[:, 0] - CAR_X, fine[:, 1] - axle_y) * self.cm
        far = np.flatnonzero(distance >= self.cfg["look_ahead_cm"])
        return tuple(fine[far[0] if len(far) else -1])

    def _steer(self, target):
        side = (target[0] - CAR_X) * self.cm
        ahead = (CAR_Y - target[1]) * self.cm + self.cfg["camera_to_rear_axle_cm"]
        curvature = 2 * side / max(side ** 2 + ahead ** 2, 1.0)
        diameter = self.cfg["turning_diameter_right_cm" if side > 0 else "turning_diameter_left_cm"]
        return float(np.clip(50 + 50 * curvature * diameter / 2, 0, 100))

    def _choose_speed(self, confidence):
        """Fast only when the wheel is almost straight and the detection is good."""
        slow, fast = self.cfg["speed_min"], self.cfg["speed_max"]
        straight = 1 - abs(self.wheel - 50) / 50
        sure = np.clip((confidence - self.min_confidence) / (0.9 - self.min_confidence), 0, 1)
        return float(slow + (fast - slow) * min(straight, sure))
