"""Turns the detected lane into Wheel % and Speed %.

Pure pursuit: choose a point on the center line a little ahead, and steer along
the circle that passes through the car and that point.

  curvature = 2 * sideways / distance^2      (1 / radius of that circle)

Wheel % is this curvature divided by the sharpest curvature the car can make,
which is measured separately for left and right. Lengths are in cm.

Additions, each with its own on/off setting in config.json:
  use_delay_compensation  The picture is old and the last commands are still on their
                          way. Predict where the car will be, and steer from there.
  use_path_planning       Plan a drive through the whole visible road (path_planner.py)
                          instead of steering to one point.
  use_inner_side          The simple version, used when path planning is off: in a corner
                          sharper than the car can turn, aim to the inner side.
  use_offset_learning     A car that pulls to one side is always beside the line on
                          straight road. Slowly add wheel until it is not.
  use_turn_power          In a sharp turn the front wheels brake the car. Add Speed %
                          that grows with the wheel angle, and more when the car almost stands.
  use_live_speed          Use the speed measured in the video (motion.py), not the table.
  use_feed_forward        Steer as much as the road bends at the place where the car will be
                          when the command works. The point ahead only corrects errors.
  use_lap_memory          Learn from the last laps of this run (lap_memory.py).
  use_racing_line         From lap 2: wide lines through the bends (lap_memory.py).
  use_speed_control       Target speeds in cm/s, the power follows the measured speed
                          (speed_control.py). Then turn power is not needed.
  use_circle_learning     Learn the real turning circles from the video (turning_circle.py).
  use_recovery            When the road is lost: a short pulse backward (recovery.py).
  use_planned_reverse     Before a bend that is too sharp for the car: a planned drive backward.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from lane_detector import CAR_X, CAR_Y, ROAD
from lap_memory import LapMemory
from motion import LiveSpeed, Odometer
from path_planner import PathPlanner, RoadMemory
from recovery import Recovery, ReversePlan
from speed_control import SpeedControl
from turning_circle import TurningCircle


class SteadySpeed(LiveSpeed):
    """The speed from the video can be wrong for half a second: on a plain white board it can
    drop from 24 to 10 cm/s although the car drives on. Then the predicted place of the car is
    wrong and the wheel turns to the wrong side. A real car cannot change its speed so fast, so
    here the speed follows the video slowly, and is kept while the video does not know it."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.raw, self.last, self.began = cfg, None, None, None

    def follow(self, time, way, measured, driving):
        self.value, kept = self.raw, self.value
        self.update(time, way, measured)
        self.raw, step = self.value, 0.0 if self.last is None else min(time - self.last, 0.2)
        self.last = time
        if not driving:                         # standing, or driving back
            self.began = None
            return
        if self.began is None:
            self.began = time
        if kept is None or time - self.began < 1.5:         # it begins to move: no memory yet
            self.value = self.raw if self.raw is not None else kept
        elif self.raw is None:
            self.value = kept
        else:
            most = self.cfg["steady_cm_s2"] * step
            self.value = kept + float(np.clip((self.raw - kept) * min(step / self.cfg["steady_s"], 1), -most, most))


@dataclass
class Command:
    wheel: float = 50.0         # 50 = straight, above 50 = right
    speed: float = 0.0
    state: str = "calibrating"  # calibrating / driving / holding / stopped / recovering
    target: tuple = None        # the point we steer to, in bird's-eye pixels
    path: np.ndarray = None     # the planned drive, in bird's-eye pixels


class Controller:
    def __init__(self, config):
        self.config, self.cfg = config, config["controller"]
        self.min_confidence = config["detector"]["min_confidence"]
        self.cm = config["track"]["road_width_cm"] / ROAD    # cm in one bird's-eye pixel
        self.wheel, self.speed = 50.0, 0.0      # speed: without the extra power for turns
        self.max_speed = 100.0      # limit for the speed, also without that extra power
        self.seen_way = 0.0         # cm driven then
        self.last_seen = None       # time of the last reliable detection
        self.last_time = 0.0        # time of the last frame
        self.sent_commands = deque()    # (time, wheel, speed), a little more than the delay
        # With the measured movement the road can be remembered for longer
        longer = {"remember_s": 20.0, "remember_back_cm": 18.0, "blind_cm": self.cfg["blind_moving_cm"]} if self.cfg["use_live_speed"] else {}
        self.memory = RoadMemory({**self.cfg, **longer})
        self.planner = PathPlanner(self.cfg, config["track"]["road_width_cm"] / 2)
        self.wheel_offset = 0.0     # learned: Wheel % added so that the car drives straight
        self.odometer = None        # begins when the road width is known
        self.live_speed = SteadySpeed(self.cfg) if self.cfg.get("use_steady_speed") else LiveSpeed()
        self.road = None            # the remembered road around the car, points in cm
        self.push = 0.0             # more power, while the car almost stands in a turn
        self.known_speed = None     # (time, cm/s) that was measured last
        self.hold = None            # (side, cm) after a drive backward because of drift
        self.driving_since = None
        self.speeds = SpeedControl(self.cfg)
        self.circle = TurningCircle(self.cfg)       # belongs to the car: kept in new_run
        self.laps = LapMemory(self.cfg, config["track"]["road_width_cm"] / 2)
        self.recovery = Recovery(self.cfg)
        self.reverse = ReversePlan(self.cfg, config["track"]["road_width_cm"] / 2, self._radius)
        self.last_reverse = None    # cm driven at the last planned drive backward
        self.need_reverse = 0       # pictures in a row that ask for one
        self.offset = 0.0           # cm from the center line, right is positive
        self.unknown_until = 0.0    # cm driven, until then `offset` is not reliable
        self.sure_count = 0         # pictures in a row with a reliable road

    def new_run(self):
        """The car was put on the road again: forget what was learned in the last run."""
        self.wheel_offset = self.push = 0.0
        self.laps.new_run()
        self.speeds.new_run()
        self.recovery.new_run()
        self.last_reverse, self.need_reverse = None, 0
        self.last_seen = None

    def summary(self, time):
        """Lines of text: the laps, and the time of each planned reverse."""
        moves = [f"{'?' if took is None else f'{took:.1f}'} s, {back:.0f} cm" for _, took, back in self.recovery.moves]
        return self.laps.summary(time) + "\nplanned reverses: " + ("; ".join(moves) or "none") + "\n" + self.circle.summary()

    def sent(self, time, wheel, speed):
        """Tell the controller what the car was really told to do (speed 0 = it stands)."""
        self.sent_commands.append((time, wheel, speed))
        while len(self.sent_commands) > 1 and self.sent_commands[1][0] <= time - self.cfg["delay_s"] - 0.5:
            self.sent_commands.popleft()

    def update(self, lane, time):
        """One command per frame. `time` is in seconds."""
        sure = lane.calibrated and lane.center is not None and lane.confidence >= self.min_confidence
        line = self._to_car(lane.center) if sure else None
        self.last_confidence = lane.confidence
        self._measure(lane, line, time)
        command = self._recover(sure, time) or self._decide(lane, line, time)
        if command.speed > 0 and self.cfg["use_speed_control"] and command.state != "recovering":
            command.speed = self._power(command, time)
        elif command.speed > 0:
            command.speed = min(command.speed, self.max_speed) + self.turn_power(command.wheel)
        self.last_time = time
        return command

    def _measure(self, lane, line, time):
        """How the car moved since the last picture, the road around it, and the place in the lap."""
        delay = self.cfg["delay_s"]         # this picture shows the commands until time - delay
        moved = self._motion(self.last_time - delay, time - delay)
        if lane.calibrated and "visible" in lane.debug:
            if self.odometer is None:
                self.odometer = Odometer(self.config)
            self.odometer.update(lane.debug["top"], lane.debug["visible"])
            if self.cfg.get("use_steady_speed"):
                driving = bool(self.sent_commands) and self.sent_commands[-1][2] > 0
                self.live_speed.follow(time, self.odometer.way, self.odometer.measured, driving)
            else:
                self.live_speed.update(time, self.odometer.way, self.odometer.measured)
            if self.cfg["use_live_speed"]:
                moved = tuple(self.odometer.last_step)
            if self.live_speed.value is not None:
                self.known_speed = (time, max(self.live_speed.value, 0.0))
        self.road = self.memory.update(line, moved, time, 4 * lane.known_from)
        self._adapt_power(time)
        if self.odometer is None:
            return
        # Beside the car only the memory knows the road. After a gap wait until it is known again
        if not self.memory.joined or self.road is None:
            self.unknown_until = self.odometer.way + self.cfg["blind_moving_cm"]
        offset = None
        if self.road is not None and len(self.road) > 20:
            middle = (0.0, self.cfg["wheelbase_cm"] / 2)
            i = int(np.hypot(*(self.road - middle).T).argmin())
            a, b = self.road[max(i - 8, 0)], self.road[min(i + 8, len(self.road) - 1)]
            angle = np.arctan2(b[0] - a[0], b[1] - a[1])
            near = self.road[i] - middle
            if np.hypot(*near) < 15 and 0 < i < len(self.road) - 1:
                self.offset = float(-near[0] * np.cos(angle) + near[1] * np.sin(angle))
                if self.odometer.way >= self.unknown_until:
                    offset = self.offset
        speed = self.sent_commands[-1][2] if self.sent_commands else 0.0
        self.speeds.turned += self.odometer.last_step[2] if speed > 0 else 0.0
        old_wheel, old_speed = self._sent_at(time - delay)
        self.speeds.measure(self._video_speed(), old_speed, self._sharp(old_wheel), min(time - self.last_time, 0.2))
        self.circle.update(self.odometer.last_step, self.odometer.measured,
                           (self._sent_at(time - delay - 0.05)[0] - 50 - self.wheel_offset) / 50, old_speed > 0)
        if line is not None and lane.confidence >= 0.7 and len(line) > 30:
            way, bends = self._bends(line)
            way = way - way[int(np.hypot(*line.T).argmin())]
            use = (line[:, 1] > self.cfg["blind_cm"]) & (way > 6) & (way < 24) & (way < way[-1] - 3)
            self.laps.see_bends(way[use][::4], bends[use][::4], lane.confidence / way[use][::4])
        self.laps.update(time, self.odometer.way, self.odometer.place, offset, speed)

    def _adapt_power(self, time):
        """The car almost stands although it was told to drive in a turn: more and more power."""
        wheel, speed = self.sent_commands[-1][1:] if self.sent_commands else (50.0, 0.0)
        if speed <= 0:
            self.driving_since = None
        elif self.driving_since is None:
            self.driving_since = time
        turning = abs(wheel - 50) / 50 > self.cfg["turn_power_from"]
        real, step = self.live_speed.value, self.cfg["turn_push_per_s"] * min(time - self.last_time, 0.1)
        if not turning or self.driving_since is None:
            self.push -= float(np.clip(self.push, -2 * step, 2 * step))     # slowly back to 0
        elif real is not None and time - self.driving_since > self.cfg["delay_s"] + 0.3:
            slow = self.cfg["turn_slow_cm_s"]
            least, most = -self.cfg["turn_power_percent"], self.cfg["turn_power_max"] - self.cfg["turn_power_percent"]
            change = step if real < slow else -2 * step if real > 1.5 * slow else 0.0
            self.push = float(np.clip(self.push + change, least, most))

    def _sent_at(self, time):
        """(wheel, speed) that was sent last before this time."""
        for t, wheel, speed in reversed(self.sent_commands):
            if t <= time:
                return wheel, speed
        return 50.0, 0.0

    @staticmethod
    def _sharp(wheel):
        return float(np.clip((abs(wheel - 50) / 50 - 0.4) / 0.4, 0, 1))

    def _video_speed(self):
        """For the motor: straight from the video, also when a steady speed is used for steering."""
        return self.live_speed.raw if self.cfg.get("use_steady_speed") else self.live_speed.value

    def _power(self, command, time):
        """Speed % that brings the car to the target speed for this place."""
        speeds, step = self.speeds, min(time - self.last_time, 0.2)
        real = self._video_speed()
        speed = max(real if real is not None else speeds.target, 0.0)
        ahead, target = self.laps.ahead(), None
        if ahead is not None and self.cfg["use_lap_memory"]:
            target = speeds.for_road(*ahead, speed, seen_end=False)
        elif self.road is not None and len(self.road) > 30:
            way, bends = self._bends(self.road)
            way = way - way[int(np.hypot(*self.road.T).argmin())]
            use = (way >= 0) & (way < way[-1] - 2)
            if use.sum() > 10:
                target = speeds.for_road(way[use], bends[use], 1.0, speed)
        if target is None or command.state == "holding":
            target = speeds.targets()[1]
        sharp = self._sharp(command.wheel)
        return speeds.drive(target, real, sharp, step, self.max_speed + sharp * self.cfg["power_turn_extra"],
                            abs(command.wheel - 50) / 50)

    def _recover(self, sure, time):
        """A command while the car is looking for the lost road, or None."""
        recovery, cfg = self.recovery, self.cfg
        self.sure_count = self.sure_count + 1 if sure else 0
        if not recovery.active and (self._start_drift_reverse(sure, time) or self._start_planned_reverse(sure, time)):
            self.laps.recovered()
        if self.odometer is not None:
            recovery.watch(time, self.odometer.way, self.live_speed.value)
        if not (cfg["use_recovery"] or recovery.active) or self.odometer is None:
            return None
        if recovery.gave_up:
            if self.sure_count < cfg["recovery_sure_frames"]:
                return Command(self.wheel, 0.0, "stopped")
            recovery.gave_up = False
        way = self.odometer.way
        if not recovery.active:
            moving = self.sent_commands and self.sent_commands[-1][2] > 0
            if sure or self.last_seen is None or not moving or time - self.last_seen < cfg["recovery_after_s"] \
                    or (self._remembers() and time - self.last_seen < 2.0):
                return None
            recovery.start(time, self._next_bend() or -self.offset, way)
            self.laps.recovered()
        planned = bool(recovery.planned)
        move = recovery.update(sure, time, way, self.live_speed.value)
        if move is None:
            if planned:                         # the wheel is ready. If the road is hidden, wait for it a moment
                self.last_seen = time
                self.speeds.power = self.cfg["reverse_push_percent"]
                return None
            self.last_seen = None               # begin again, without the old wheel
            return None
        self.wheel = move[0]
        self.speed = self.cfg["speed_min"]
        return Command(*move, "stopped" if recovery.gave_up else "recovering")

    def _start_drift_reverse(self, sure, time):
        """One short drive backward in a bend that is sharper than the car can turn, just before
        the outer wheel reaches the line. In such a bend the camera sees only one line and can
        be wrong about the place on the road. So this uses the map (in lap 1: what the camera
        saw before the bend): how far the car drifts out although the wheel is turned fully."""
        cfg, laps = self.cfg, self.laps
        if not cfg.get("use_drift_reverse") or self.odometer is None or laps.last_way is None:
            return False
        way = self.odometer.way
        moving = self.sent_commands and self.sent_commands[-1][2] > 0
        if not moving or way < 15 or (self.last_reverse is not None and way < self.last_reverse + cfg["drift_again_cm"]):
            return False
        speed = max(self._real_speed(self.sent_commands[-1][2], self.wheel), 0.0)
        ahead = speed * cfg["delay_s"] + speed ** 2 / 2 / cfg["reverse_brake_cm_s2"]
        found = laps.drift(-30, ahead, lambda right: self.circle.diameter[right] / 2)
        if found is None:
            return False
        drift, side = found
        turned = (self.wheel - 50) / 50 * side
        if drift < cfg["drift_reverse_cm"] or turned < 0.8:
            return False
        self.last_reverse = way
        self.recovery.start(time, side, way, (50 - 50 * side, cfg["drift_back_cm"]), speed)
        self.hold = (side, way)
        return True

    def _next_bend(self, place=(0.0, 0.0, 0.0)):
        """+1 when the next bend of the remembered road turns right, -1 left, 0 when there is none."""
        if self.road is None or len(self.road) < 20:
            return 0
        way, bends = self._bends(self.road)
        here = way[int(np.hypot(*(self.road - place[:2]).T).argmin())]
        ahead = np.flatnonzero((way > here) & (np.abs(bends) > self.cfg["bend_from"] * 1.5))
        if not len(ahead):
            return 0
        near = (way >= way[ahead[0]]) & (way < way[ahead[0]] + 6)
        return 1 if bends[near].mean() > 0 else -1

    def _start_planned_reverse(self, sure, time):
        """True when the bend ahead cannot be finished between the lines, and going back helps."""
        cfg = self.cfg
        moving = self.sent_commands and self.sent_commands[-1][2] > 0
        if not cfg["use_planned_reverse"] or not sure or not moving or self.odometer is None \
                or self.odometer.way < max(15, self.unknown_until) or self.road is None \
                or self.last_confidence < 0.7:
            return False
        way = self.odometer.way
        if self.last_reverse is not None and way < self.last_reverse + cfg["reverse_again_cm"]:
            return False                        # one for each bend
        # Until the car stands it drives on for the delay
        delay = cfg["delay_s"]
        place = self._motion(time - delay, time)
        speed = self._real_speed(self.sent_commands[-1][2], self.wheel)
        more, bend = speed * delay / 2, float(self._curvature(self.wheel))
        stands = (place[0] + more * np.sin(place[2]), place[1] + more * np.cos(place[2]), place[2] + more * bend)
        side = self._next_bend(place)
        plan = self.reverse.plan(self.road, place, stands, side) if side else None
        self.need_reverse = self.need_reverse + 1 if plan else 0
        if self.need_reverse < cfg["reverse_sure_frames"]:
            return False
        self.need_reverse, self.last_reverse = 0, way
        self.recovery.start(time, side, way, plan, speed)
        return True

    def turn_power(self, wheel):
        """Extra Speed % that keeps the car moving in a sharp turn: 0 up to
        turn_power_from (share of the full wheel), then growing to turn_power_percent."""
        if not self.cfg["use_turn_power"]:
            return 0.0
        start = self.cfg["turn_power_from"]
        share = (abs(wheel - 50) / 50 - start) / (1 - start)
        return (self.cfg["turn_power_percent"] + self.push) * float(np.clip(share, 0, 1))

    def _decide(self, lane, line, time):
        sure = line is not None
        # Where the car will be when a command sent now starts to work
        place = (0.0, 0.0, 0.0)
        if self.cfg["use_delay_compensation"]:
            place = self._motion(time - self.cfg["delay_s"], time)
        plan = self._plan(place) if self.cfg["use_path_planning"] else None
        if sure:
            if self.cfg["use_offset_learning"]:
                self._learn_offset(line, lane.confidence, time)
            if plan:
                wheel, target, path = plan[0], None, self._to_view(plan[1])
            else:
                # The remembered road also knows the part next to the car, which the camera cannot see
                joined = self.cfg["use_live_speed"] and self.memory.joined and self.road is not None
                aim = self.road if joined else line
                aim = self._inner_side(aim) if self.cfg["use_inner_side"] else aim
                road = self.road
                if self.cfg["use_lap_memory"]:
                    aim, road = self._shifted(aim), None if road is None else self._shifted(road)
                forward = self._map_forward(road, place) if self.cfg.get("use_map_steering") else None
                if forward is None and self.cfg["use_feed_forward"]:
                    forward = self._feed_forward(road, place, time)
                goal, bend = forward or (self._target(aim, place), 0.0)
                wheel, target, path = self._steer(goal, place, bend), tuple(self._to_view(goal)), None
            self._turn_wheel(wheel, time)
            self.last_seen = time
            self.seen_way = self.odometer.way if self.odometer is not None else 0.0
            self.speed = self._choose_speed(lane.confidence)
            return Command(self.wheel, self.speed, "driving", target, path)
        if self.last_seen is None:
            return Command()
        if self._remembers():
            goal = self._target(self._shifted(self.road) if self.cfg["use_lap_memory"] else self.road, place)
            self._turn_wheel(self._steer(goal, place), time)
            return Command(self.wheel, self.cfg["speed_min"], "holding", tuple(self._to_view(goal)))
        # No reliable lane: follow the plan on the remembered road, or keep the wheel.
        # Slow down, and stop after a short time.
        if time - self.last_seen >= self.cfg["stop_after_s"] - 1e-6:
            return Command(self.wheel, 0.0, "stopped")
        if plan:
            self._turn_wheel(plan[0], time)
        return Command(self.wheel, min(self.speed, self.cfg["speed_min"]), "holding")

    def _remembers(self):
        """The road is hidden, for example behind a sharp bend, but it was seen a few cm ago:
        drive on by the remembered road, for blind_drive_cm at most."""
        if not self.cfg["blind_drive_cm"] or not self.cfg["use_live_speed"] or self.odometer is None \
                or self.road is None or len(self.road) < 20:
            return False
        ahead = np.hypot(*np.diff(self.road, axis=0).T)[int(np.hypot(*self.road.T).argmin()):].sum()
        return self.odometer.way - self.seen_way < self.cfg["blind_drive_cm"] and ahead > 10

    def _turn_wheel(self, wheel, time):
        """Add the learned offset, and do not let one bad frame jerk the wheel."""
        if self.hold is not None:       # after a drive backward first go on into the bend
            side, way = self.hold
            back = self.recovery.moves[-1][2] if self.recovery.moves else 0.0
            if self.odometer.way - (way - back) < self.cfg["drift_hold_cm"]:
                wheel = 50 + 50 * side
            else:
                self.hold = None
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

    def _shifted(self, line):
        """The line moved sideways by what the last laps taught, at every place."""
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        way -= way[int(np.hypot(*line.T).argmin())]
        along = np.gradient(line, axis=0)
        along /= np.maximum(np.hypot(*along.T), 1e-6)[:, None]
        return line + self.laps.aim_shift(way)[:, None] * np.stack([along[:, 1], -along[:, 0]], 1)

    def _feed_forward(self, road, place, time):
        """(point ahead if the road went on straight, curvature of the road) at the place where
        the car will be, or None when too little road is known there."""
        if road is None or len(road) < 20:
            return None
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(road, axis=0).T))]
        here = way[int(np.hypot(*(road - place[:2]).T).argmin())]
        at = here + self.cfg["forward_early_cm"]
        if not self.cfg["use_delay_compensation"]:      # then `place` is still where the car was
            speed = self.sent_commands[-1][2] if self.sent_commands else 0.0
            at += self._real_speed(speed, self.wheel) * self.cfg["delay_s"]
        half = self.cfg["forward_half_cm"]
        # Next to the car only the remembered road is known, so first drive a little.
        # The end of the road is less sure: do not use the curvature beyond what was seen.
        if self.odometer is None or self.odometer.way < 10 or at + half / 2 > way[-1] or here < half / 2:
            return None
        point, along, _ = self._arc(road, way, here, half)
        bend = self._arc(road, way, at, half)[2]
        most = 1.0 / min(self._radius(True), self._radius(False))
        return point + self.cfg["look_ahead_cm"] * along, float(np.clip(bend, -most, most))

    def _map_forward(self, road, place):
        """Steering from the map of lap 1: the map gives the bend, the camera only corrects.

        Returns (point ahead if the road went on straight, curvature from the map) at the place
        where the car will be when this command starts to work, or None when the place in the
        lap is not known. Then the car drives by the camera, as in lap 1."""
        if road is None or len(road) < 20:
            return None
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(road, axis=0).T))]
        now = way[int(np.hypot(*road.T).argmin())]
        here = way[int(np.hypot(*(road - place[:2]).T).argmin())]
        half = self.cfg["map_smooth_cm"]
        bend = self.laps.bend_at(here - now + self.cfg["map_early_cm"], half)
        if bend is None or here < 1 or here > way[-1] - 1:
            return None
        point, along, seen = self._arc(road, way, here, self.cfg["forward_half_cm"])
        share = self.cfg["map_share"]
        bend = share * bend + (1 - share) * float(np.clip(seen, -0.15, 0.15))
        most = 1.0 / min(self._radius(True), self._radius(False))
        return point + self.cfg["map_look_cm"] * along, float(np.clip(bend, -most, most))

    @staticmethod
    def _arc(road, way, at, half):
        """A smooth curve through the road around `at`: (point, direction, curvature) there."""
        near = np.abs(way - at) <= half
        points, d = road[near], way[near] - at
        ax, bx, x = np.polyfit(d, points[:, 0], 2)
        ay, by, y = np.polyfit(d, points[:, 1], 2)
        size = max(np.hypot(bx, by), 1e-6)
        # right is positive: x grows to the right and y ahead
        return np.array([x, y]), np.array([bx, by]) / size, 2 * (ax * by - ay * bx) / size ** 3

    def _plan(self, place):
        """Plan a drive through all of the remembered road."""
        road = self.road
        if road is None:
            return None
        return self.planner.plan(road, place, self.wheel - self.wheel_offset, self._curvature)

    def _motion(self, start, stop):
        """How far the commands sent between these times move the car: (right, ahead, angle)."""
        right = ahead = angle = 0.0
        ends = [c[0] for c in list(self.sent_commands)[1:]] + [stop]
        for (begin, wheel, speed), end in zip(self.sent_commands, ends):
            way = self._real_speed(speed, wheel) * max(min(end, stop) - max(begin, start), 0.0)
            turn = way * self._curvature(wheel - self.wheel_offset)
            right += way * np.sin(angle + turn / 2)
            ahead += way * np.cos(angle + turn / 2)
            angle += turn
        return right, ahead, angle

    def _real_speed(self, speed, wheel):
        """cm/s: measured in the video, or from the table when that is not reliable."""
        live = self.live_speed.value
        if speed > 0 and self.cfg["use_live_speed"] and live is not None:
            return max(live, 0.0)
        if speed > 0 and self.cfg.get("hold_speed_s") and self.known_speed is not None \
                and self.last_time is not None and self.last_time - self.known_speed[0] < self.cfg["hold_speed_s"]:
            return self.known_speed[1]          # not measured for a moment: it cannot change much
        if speed < 0 and self.cfg.get("use_drift_reverse"):     # the table is only for driving forward
            return max(live, -25.0) if live is not None and live < 0 else -8.0
        if self.cfg["use_speed_control"]:
            sharp = self._sharp(wheel)
            ratio = self.speeds.ratio[0] * (1 - sharp) + self.speeds.ratio[1] * sharp
            return np.sign(speed) * self._cm_per_s(abs(speed)) * ratio
        # The extra power only replaces what the turn takes, it does not make the car faster
        return np.sign(speed) * self._cm_per_s(max(abs(speed) - self.turn_power(wheel), 0))

    def _cm_per_s(self, speed):
        return float(np.interp(speed, *zip(*self.cfg["speed_points"])))

    def _radius(self, right):
        """The smallest circle the car can drive, to this side. Until it is measured in this
        run, assume that the car turns less than config.json says."""
        margin = self.cfg["turning_margin_known" if self.circle.known(bool(right)) else "turning_margin"]
        return self.circle.diameter[bool(right)] / 2 * margin

    def _table(self):
        """(wheel shares, curvatures) measured on the real car: it turns little near the middle and
        to the left, and a lot soon to the right. Scaled to the circles learned in this run."""
        share, curve = (np.array(v, float) for v in zip(*self.cfg["steer_points"]))
        scale = [abs(curve[i]) * self.circle.diameter[right] / 2 for i, right in ((0, False), (-1, True))]
        return share, curve / np.where(curve < 0, *scale)

    def _curvature(self, wheel):
        if self.cfg.get("use_steer_table"):
            share, curve = self._table()
            return np.interp((np.asarray(wheel) - 50) / 50, share, curve)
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
        far = np.flatnonzero(distance >= self.cfg["look_ahead_cm"] + self.cfg["look_ahead_s"] * max(self.live_speed.value or 0, 0))
        # after the prediction, the start of the line can be far behind the car
        far = far[far > distance.argmin()]
        return line[far[0] if len(far) else -1]

    def _steer(self, goal, place, bend=0.0):
        """Wheel % toward the goal; bend: curvature to add, when the goal does not include it."""
        right, ahead, angle = place
        dx, dy = goal[0] - right, goal[1] - ahead
        side = dx * np.cos(angle) - dy * np.sin(angle)
        curvature = 2 * side / max(dx ** 2 + dy ** 2, 1.0) + bend
        if self.cfg.get("use_steer_table"):
            share, curve = self._table()
            return float(50 + 50 * np.interp(self.cfg["steer_gain"] * curvature, curve, share))
        return float(np.clip(50 + 50 * curvature * self.circle.diameter[bool(curvature > 0)] / 2 * self.cfg["turning_margin"], 0, 100))

    def _choose_speed(self, confidence):
        """Fast only when the wheel is almost straight and the detection is good."""
        slow, fast = self.cfg["speed_min"], self.cfg["speed_max"]
        straight = 1 - abs(self.wheel - 50) / 50
        sure = np.clip((confidence - self.min_confidence) / (0.9 - self.min_confidence), 0, 1)
        if self.cfg["use_speed_control"]:
            return slow                     # above 0 = drive. _power decides how much
        return float(slow + (fast - slow) * min(straight, sure))
