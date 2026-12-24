"""Turns the detected lane into Wheel % and Speed %.

path_planner.py turns the center line into a path that the car can really drive.
Pure pursuit: choose a point on this path a little ahead, and steer along the
circle that passes through the car and that point.

  curvature = 2 * sideways / distance^2      (1 / radius of that circle)

Wheel % is this curvature divided by the sharpest curvature the car can make,
which is measured separately for left and right. Lengths are in cm.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from lane_detector import CAR_X, CAR_Y, ROAD
from path_planner import STEP_CM, STEPS, plan, resample, smooth


@dataclass
class Command:
    wheel: float = 50.0         # 50 = straight, above 50 = right
    speed: float = 0.0
    state: str = "calibrating"  # calibrating / driving / from memory / holding / stopped
    target: tuple = None        # the point we steer to, in bird's-eye pixels
    path: np.ndarray = None     # the planned path, same units


class Controller:
    def __init__(self, config):
        self.cfg = config["controller"]
        self.min_confidence = config["detector"]["min_confidence"]
        self.cm = config["track"]["road_width_cm"] / ROAD    # cm in one bird's-eye pixel
        self.wheel, self.speed = 50.0, 0.0
        self.last_seen = None       # time of the last reliable detection
        self.last_time = 0.0        # time of the last frame
        self.last_command = None
        self.motion_known = False   # True when we drive the car, False on a recorded video
        self.sent = deque(maxlen=50)    # (start, end, wheel, speed) of earlier commands

    def update(self, lane, time):
        """One command per frame. `time` is in seconds."""
        if self.last_command is not None:
            self.sent.append((self.last_time, time, self.last_command.wheel, self.last_command.speed))
        command = self._decide(lane, time)
        self.last_time, self.last_command = time, command
        return command

    def _decide(self, lane, time):
        if lane.calibrated and lane.center is not None and lane.confidence >= self.min_confidence:
            bend, path, target = self._turn_wheel(lane.center, time)
            self.last_seen = time
            self.speed = self._choose_speed(bend, lane.confidence)
            return Command(self.wheel, self.speed, "driving", target, path)
        if self.last_seen is None:
            return Command()
        # No reliable lane: slow down, and stop after a short time.
        slow, lost = min(self.speed, self.cfg["speed_min"]), time - self.last_seen + 1e-6
        if self.motion_known and lane.source == "memory" and lost < self.cfg["memory_stop_after_s"]:
            # In a tight turn the road leaves the picture: follow the road we saw before
            _, path, target = self._turn_wheel(lane.center, time)
            return Command(self.wheel, slow, "from memory", target, path)
        if lost >= self.cfg["stop_after_s"]:
            return Command(self.wheel, 0.0, "stopped")
        return Command(self.wheel, slow, "holding")             # keep the last wheel

    def _turn_wheel(self, center, time):
        """Set the new wheel, lightly smoothed and with a limited rate of change."""
        wheel, bend, path, target = self._follow(center, time)
        if self.last_seen is not None:          # one bad frame must not jerk the wheel
            wheel = self.wheel + self.cfg["wheel_new_share"] * (wheel - self.wheel)
            most = self.cfg["wheel_change_per_s"] * min(time - self.last_time, 0.1)
            wheel = float(np.clip(wheel, self.wheel - most, self.wheel + most))
        self.wheel = wheel
        return bend, path, target

    def _curvature_limit(self, side):
        """Sharpest curvature the car can make to this side (1/cm)."""
        name = "turning_diameter_right_cm" if side > 0 else "turning_diameter_left_cm"
        return 2 / self.cfg[name]

    def _moved(self, begin, finish):
        """Movement of the car caused by the commands sent between two times:
        (side, ahead, turn to the right), in cm and radians."""
        side = ahead = turn = 0.0
        for start, end, wheel, speed in self.sent:
            dt = min(end, finish) - max(start, begin)
            if dt > 0:
                way = speed / 100 * self.cfg["speed_100_cm_s"] * dt
                bend = way * (wheel - 50) / 50 * self._curvature_limit(wheel - 50)
                side += way * np.sin(turn + bend / 2)
                ahead += way * np.cos(turn + bend / 2)
                turn += bend
        return side, ahead, turn

    def _from_car(self, points, moved):
        """Bird's-eye points -> cm (side, ahead) from the rear axle, after the car moved."""
        side0, ahead0, turn = moved
        side = (points[:, 0] - CAR_X) * self.cm - side0
        ahead = (CAR_Y - points[:, 1]) * self.cm + self.cfg["camera_to_rear_axle_cm"] - ahead0
        return (side * np.cos(turn) - ahead * np.sin(turn),
                side * np.sin(turn) + ahead * np.cos(turn))

    def move_line(self, line, time):
        """Where a line from the previous frame should be in the frame that arrives now.
        Only for a car that we drive ourselves; call it before update()."""
        if line is None or self.last_command is None:
            return line
        self.motion_known = True
        delay = self.cfg["delay_s"]
        self.sent.append((self.last_time, time, self.last_command.wheel, self.last_command.speed))
        moved = self._moved(self.last_time - delay, time - delay)
        self.sent.pop()
        side, ahead = self._from_car(line, moved)
        return np.stack([CAR_X + side / self.cm,
                         CAR_Y - (ahead - self.cfg["camera_to_rear_axle_cm"]) / self.cm],
                        1).astype(np.float32)

    def _to_view(self, points, moved):
        """The opposite of _from_car: cm from the rear axle -> bird's-eye points."""
        side0, ahead0, turn = moved
        side = points[:, 0] * np.cos(turn) + points[:, 1] * np.sin(turn) + side0
        ahead = -points[:, 0] * np.sin(turn) + points[:, 1] * np.cos(turn) + ahead0
        return np.stack([CAR_X + side / self.cm,
                         CAR_Y - (ahead - self.cfg["camera_to_rear_axle_cm"]) / self.cm], 1)

    def _follow(self, center, time):
        """Pure pursuit along the planned path. Returns the wheel, how sharp the path
        ahead bends (1 = all the car can do), the path and the target point."""
        # The picture is old and a command needs time to act (delay compensation):
        # look at the line from the place where the car will be when this command acts.
        # On a recorded video our commands did not move the car, so nothing to correct.
        moved = self._moved(time - self.cfg["delay_s"], time) if self.motion_known else (0, 0, 0)
        line = resample(np.stack(self._from_car(center, moved), 1))
        line = smooth(line, self.cfg["line_smoothing_cm"])
        # the line at the car: the nearest point that does not lead backward
        nearest = int(np.hypot(*line.T).argmin())
        line = line[nearest:nearest + 45]
        if len(line) < 3:                       # almost nothing is left of the line
            line = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]) + line[:1]
        end = line[-1] - line[-min(5, len(line))]       # a short line: continue it straight
        extra = max(0, 40 - len(line))
        line = np.vstack([line, line[-1] + np.arange(1, extra + 1)[:, None]
                          * end / max(np.hypot(*end), 1e-6)])
        path, steering, _ = plan(line, self._curvature_limit(-1), self._curvature_limit(1),
                                 (self.wheel - 50) / 50, self.cfg["path_max_sideways_cm"],
                                 self.cfg["wheelbase_cm"])

        distance = np.hypot(*path.T)
        far = np.flatnonzero(distance >= self.cfg["look_ahead_cm"])
        i = far[0] if len(far) else len(path) - 1
        side = path[i, 0]
        # A target behind the car: turn as sharply as possible
        bend = 2 * side / max(distance[i] ** 2, 1.0) if path[i, 1] > 0 else np.sign(side)
        wheel = float(np.clip(50 + 50 * bend / self._curvature_limit(side), 0, 100))

        coming = steering[:int(np.ceil(self.cfg["slow_down_before_cm"] / (STEPS * STEP_CM)))]
        view = self._to_view(path, moved)
        return wheel, float(np.abs(coming).max()), view, tuple(view[i])

    def _choose_speed(self, bend, confidence):
        """Fast only when the wheel and the road ahead are straight and the detection is good."""
        slow, fast = self.cfg["speed_min"], self.cfg["speed_max"]
        straight = 1 - max(abs(self.wheel - 50) / 50, bend)
        sure = np.clip((confidence - self.min_confidence) / (0.9 - self.min_confidence), 0, 1)
        return float(slow + (fast - slow) * min(straight, sure))
