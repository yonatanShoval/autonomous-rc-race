"""Learns the real turning circle of the car while it drives, separately for left and right.

Over every few cm with a sharp and steady wheel:
  curvature = turning in the video / distance in the video
  diameter at full wheel = 2 / curvature * (share of the full wheel that was sent)
The wheel is the one that this picture shows, so the delay is taken into account.
Begins with the values of config.json, and stays between 18 and 38 cm.
"""
import numpy as np


class TurningCircle:
    def __init__(self, cfg):
        self.cfg = cfg
        self.start = {True: cfg["turning_diameter_right_cm"], False: cfg["turning_diameter_left_cm"]}   # key: right?
        self.diameter = dict(self.start)
        self.count = {True: 0, False: 0}        # reliable measurements
        self._begin()

    def _begin(self):
        self.way = self.turn = self.wheel_way = 0.0
        self.wheels = []

    def update(self, step, measured, wheel, driving):
        """step: movement since the last picture (right, ahead, angle). wheel: share of the full
        wheel in this picture, -1 = left, without the learned offset."""
        cfg = self.cfg
        if not cfg["use_circle_learning"]:
            return
        self.wheels.append(wheel)
        steady = min(self.wheels) > 0.5 or max(self.wheels) < -0.5
        if not measured or not driving or step[1] <= 0 or not steady or np.ptp(self.wheels) > 0.4:
            self._begin()
            return
        self.way += step[1]
        self.turn += step[2]
        self.wheel_way += abs(wheel) * step[1]
        if self.way < cfg["circle_every_cm"]:
            return
        right = wheel > 0
        # The video shows turns a little too large: over a whole lap about 8% more than 360 degrees
        turn = self.turn * (1 if right else -1) / cfg["circle_video_turns"]
        found = 2 * self.wheel_way / turn if turn > 0.02 else 99.0
        self._begin()
        low, high = cfg["circle_least_cm"], cfg["circle_most_cm"]
        if not 0.75 * low < found < 1.4 * high:
            return                              # not possible: the measurement is wrong
        self.count[right] += 1
        share = max(1 / (self.count[right] + 1), cfg["circle_new_share"])
        self.diameter[right] = float(np.clip(self.diameter[right] + share * (found - self.diameter[right]), low, high))

    def known(self, right):
        return self.count[right] >= 3

    def summary(self):
        return "turning circle (cm): " + ", ".join(
            f"{'right' if r else 'left'} {self.diameter[r]:.1f} (began {self.start[r]:g}, {self.count[r]} measurements)"
            for r in (True, False))
