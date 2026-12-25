"""Turns the detected lane into Wheel % and Speed %.

Pure pursuit: choose a point on the center line a little ahead, and steer along
the circle that passes through the car and that point.

  curvature = 2 * sideways / distance^2      (1 / radius of that circle)

Wheel % is this curvature divided by the sharpest curvature the car can make,
which is measured separately for left and right. Lengths are in cm.

Four additions, each with its own on/off setting in config.json:
  use_delay_compensation  The picture is old and the last commands are still on their
                          way. Predict where the car will be, and steer from there.
  use_path_planning       Plan a drive through the whole visible road (path_planner.py)
                          instead of steering to one point.
  use_inner_side          The simple version, used when path planning is off: in a corner
                          sharper than the car can turn, aim to the inner side.
  use_offset_learning     A car that pulls to one side is always beside the line on
                          straight road. Slowly add wheel until it is not.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from lane_detector import CAR_X, CAR_Y, ROAD
from path_planner import PathPlanner, RoadMemory


@dataclass
class Command:
    wheel: float = 50.0         # 50 = straight, above 50 = right
    speed: float = 0.0
    state: str = "calibrating"  # calibrating / driving / holding / stopped
    target: tuple = None        # the point we steer to, in bird's-eye pixels
    path: np.ndarray = None     # the planned drive, in bird's-eye pixels


class Controller:
    def __init__(self, config):
        self.cfg = config["controller"]
        self.min_confidence = config["detector"]["min_confidence"]
        self.cm = config["track"]["road_width_cm"] / ROAD    # cm in one bird's-eye pixel
        self.wheel, self.speed = 50.0, 0.0
        self.last_seen = None       # time of the last reliable detection
        self.last_time = 0.0        # time of the last frame
        self.sent_commands = deque()    # (time, wheel, speed), a little more than the delay
        self.memory = RoadMemory(self.cfg)
        self.planner = PathPlanner(self.cfg, config["track"]["road_width_cm"] / 2)
        self.wheel_offset = 0.0     # learned: Wheel % added so that the car drives straight

    def new_run(self):
        """The car was put on the road again: forget what was learned in the last run."""
        self.wheel_offset = 0.0

    def sent(self, time, wheel, speed):
        """Tell the controller what the car was really told to do (speed 0 = it stands)."""
        self.sent_commands.append((time, wheel, speed))
        while len(self.sent_commands) > 1 and self.sent_commands[1][0] <= time - self.cfg["delay_s"] - 0.5:
            self.sent_commands.popleft()

    def update(self, lane, time):
        """One command per frame. `time` is in seconds."""
        command = self._decide(lane, time)
        self.last_time = time
        return command

    def _decide(self, lane, time):
        sure = lane.calibrated and lane.center is not None and lane.confidence >= self.min_confidence
        line = self._to_car(lane.center) if sure else None
        # Where the car will be when a command sent now starts to work
        place = (0.0, 0.0, 0.0)
        if self.cfg["use_delay_compensation"]:
            place = self._motion(time - self.cfg["delay_s"], time)
        plan = self._plan(line, place, time) if self.cfg["use_path_planning"] else None
        if sure:
            if self.cfg["use_offset_learning"]:
                self._learn_offset(line, lane.confidence, time)
            if plan:
                wheel, target, path = plan[0], None, self._to_view(plan[1])
            else:
                aim = self._inner_side(line) if self.cfg["use_inner_side"] else line
                goal = self._target(aim, place)
                wheel, target, path = self._steer(goal, place), tuple(self._to_view(goal)), None
            self._turn_wheel(wheel, time)
            self.last_seen = time
            self.speed = self._choose_speed(lane.confidence)
            return Command(self.wheel, self.speed, "driving", target, path)
        if self.last_seen is None:
            return Command()
        # No reliable lane: follow the plan on the remembered road, or keep the wheel.
        # Slow down, and stop after a short time.
        if time - self.last_seen >= self.cfg["stop_after_s"] - 1e-6:
            return Command(self.wheel, 0.0, "stopped")
        if plan:
            self._turn_wheel(plan[0], time)
        return Command(self.wheel, min(self.speed, self.cfg["speed_min"]), "holding")

    def _turn_wheel(self, wheel, time):
        """Add the learned offset, and do not let one bad frame jerk the wheel."""
        wheel = float(np.clip(wheel + self.wheel_offset, 0, 100))
        if self.last_seen is not None:
            wheel = self.wheel + self.cfg["wheel_new_share"] * (wheel - self.wheel)
            most = self.cfg["wheel_change_per_s"] * min(time - self.last_time, 0.1)
            wheel = float(np.clip(wheel, self.wheel - most, self.wheel + most))
        self.wheel = wheel

    # Below, points are (cm to the right, cm ahead) of the rear axle in the picture.
    def _to_car(self, center):
        """The center line in cm, with a point about every 2.5 mm."""
        fine = np.concatenate([np.linspace(p, q, 5)[:-1] for p, q in zip(center[:-1], center[1:])]
                              + [center[-1:]])
        return np.stack([(fine[:, 0] - CAR_X) * self.cm,
                         (CAR_Y - fine[:, 1]) * self.cm + self.cfg["camera_to_rear_axle_cm"]], 1)

    def _to_view(self, points):
        """Back to bird's-eye pixels, for drawing."""
        x, y = np.moveaxis(np.asarray(points), -1, 0)
        return np.stack([CAR_X + x / self.cm, CAR_Y - (y - self.cfg["camera_to_rear_axle_cm"]) / self.cm], -1)

    def _plan(self, line, place, time):
        """Remember the road, and plan a drive through all of it."""
        delay = self.cfg["delay_s"]         # this picture shows the commands until time - delay
        moved = self._motion(self.last_time - delay, time - delay)
        road = self.memory.update(line, moved, time)
        if road is None:
            return None
        return self.planner.plan(road, place, self.wheel - self.wheel_offset, self._curvature)

    def _motion(self, start, stop):
        """How far the commands sent between these times move the car: (right, ahead, angle)."""
        right = ahead = angle = 0.0
        ends = [c[0] for c in list(self.sent_commands)[1:]] + [stop]
        for (begin, wheel, speed), end in zip(self.sent_commands, ends):
            way = self._cm_per_s(speed) * max(min(end, stop) - max(begin, start), 0.0)
            turn = way * self._curvature(wheel - self.wheel_offset)
            right += way * np.sin(angle + turn / 2)
            ahead += way * np.cos(angle + turn / 2)
            angle += turn
        return right, ahead, angle

    def _cm_per_s(self, speed):
        return float(np.interp(speed, *zip(*self.cfg["speed_points"])))

    def _radius(self, right):
        """The smallest circle the car can drive, to this side. It was measured at a higher
        speed than we race at, so assume that the car turns a little less than measured."""
        measured = self.cfg["turning_diameter_right_cm" if right else "turning_diameter_left_cm"] / 2
        return measured * self.cfg["turning_margin"]

    def _curvature(self, wheel):
        return (wheel - 50) / 50 / np.where(np.asarray(wheel) > 50, self._radius(True), self._radius(False))

    def _bends(self, line):
        """Curvature at every point, measured over bend_length_cm. Right is positive."""
        step = np.diff(line, axis=0)
        way = np.r_[0, np.cumsum(np.hypot(*step.T))]
        angle = np.unwrap(np.arctan2(step[:, 0], step[:, 1]))
        half = self.cfg["bend_length_cm"] / 2
        middle = (way[:-1] + way[1:]) / 2
        return way, (np.interp(way + half, middle, angle) - np.interp(way - half, middle, angle)) / (2 * half)

    def _inner_side(self, line):
        """Shift the line to the inner side where it bends more than the car can."""
        way, bend = self._bends(line)
        radius = np.where(bend > 0, self._radius(True), self._radius(False))
        too_sharp = np.clip((np.abs(bend) * radius - 1) / self.cfg["inner_full_at"], 0, 1)
        shift = np.sign(bend) * too_sharp * self.cfg["inner_side_cm"]
        # Move over gradually, starting before the corner
        near = np.maximum(1 - np.abs(way[:, None] - way) / self.cfg["inner_blend_cm"], 0)
        shift = near @ shift / near.sum(1)
        along = np.gradient(line, axis=0)
        along /= np.maximum(np.hypot(*along.T), 1e-6)[:, None]
        return line + shift[:, None] * np.stack([along[:, 1], -along[:, 0]], 1)

    def _learn_offset(self, line, confidence, time):
        """Integral term: slow, limited, and only on straight road with a sure detection."""
        # Close to the car the camera sees no road, there the line is only a guess
        near, far = self.cfg["learn_from_cm"], self.cfg["learn_to_cm"]
        part = line[(line[:, 1] >= near) & (line[:, 1] <= far)]
        if len(part) < 8 or line[-1, 1] < far:
            return
        slope, _ = np.polyfit(part[:, 1], part[:, 0], 1)
        middle = np.polyval(np.polyfit(part[:, 1], part[:, 0], 1), part[:, 1])
        straight = np.abs(part[:, 0] - middle).max() < self.cfg["learn_max_bend_cm"] and abs(slope) < 0.3
        if not straight \
                or confidence < self.cfg["learn_min_confidence"] \
                or not self.sent_commands or self.sent_commands[-1][2] <= 0:    # it stands still
            return
        beside = part[0, 0]                 # above 0: the line is to the right of the car
        step = self.cfg["learn_per_cm_s"] * beside * min(time - self.last_time, 0.1)
        most = self.cfg["learn_max_wheel"]
        self.wheel_offset = float(np.clip(self.wheel_offset + step, -most, most))

    def _target(self, line, place):
        """The point of the line at the look-ahead distance from the place of the car."""
        distance = np.hypot(line[:, 0] - place[0], line[:, 1] - place[1])
        far = np.flatnonzero(distance >= self.cfg["look_ahead_cm"])
        # after the prediction, the start of the line can be far behind the car
        far = far[far > distance.argmin()]
        return line[far[0] if len(far) else -1]

    def _steer(self, goal, place):
        right, ahead, angle = place
        dx, dy = goal[0] - right, goal[1] - ahead
        side = dx * np.cos(angle) - dy * np.sin(angle)
        curvature = 2 * side / max(dx ** 2 + dy ** 2, 1.0)
        return float(np.clip(50 + 50 * curvature * self._radius(side > 0), 0, 100))

    def _choose_speed(self, confidence):
        """Fast only when the wheel is almost straight and the detection is good."""
        slow, fast = self.cfg["speed_min"], self.cfg["speed_max"]
        straight = 1 - abs(self.wheel - 50) / 50
        sure = np.clip((confidence - self.min_confidence) / (0.9 - self.min_confidence), 0, 1)
        return float(slow + (fast - slow) * min(straight, sure))
