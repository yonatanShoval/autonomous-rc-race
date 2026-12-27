"""Gets the car back when the road is lost, in a short time and with a few tries.

  stop -> short strong pulse backward -> stand still and look -> slowly forward, toward the
  side where the road was last seen -> stand still and look -> the next try

It ends as soon as the road is seen reliably in a few pictures in a row, in any part.
The picture is 0.4 s old, so the pulse is limited by time and by distance.
Speed below 0 means backward.

A planned reverse is one quick move that is known before it starts, so it does not wait for
the picture: strong power backward at once (this also brakes), the wheel turns when the car
no longer rolls forward, turns back to the bend just before the end, and then a short push
forward. The distance is measured afterwards, and corrects the time of the next reverse.

ReversePlan is for a bend that is sharper than the car can turn. While the road is still
seen, it tries simple drives with the real turning circles. If none of them stays between
the lines, it looks for a short drive backward after which one does, and the wheels stay
between the lines also on the way back.
"""
import numpy as np

from path_planner import distance_map

STEP = 1.0                  # cm between two checked places of a drive


class ReversePlan:
    def __init__(self, cfg, half_road, radius):
        """radius(right): the smallest circle the car can really drive to this side."""
        self.cfg, self.radius = cfg, radius
        self.limit = half_road - cfg["reverse_line_cm"]     # a wheel must be this near the center line
        # Simple drives: one wheel angle, and from some distance on another one. -1 = full left
        turns = np.linspace(-1, 1, 9)
        first, second, switch = np.meshgrid(turns, turns, [2.0, 4.0, 7.0, 10.0, 14.0], indexing="ij")
        self.first, self.second, self.switch = first.ravel(), second.ravel(), switch.ravel()

    def _bend(self, turn):
        turn = np.asarray(turn, float)
        return turn / np.where(turn > 0, self.radius(True), self.radius(False))

    def _worst_wheel(self, distance, x, y, angle):
        """For each drive (column) and place (row): distance of the worst wheel from the center line."""
        half, front = self.cfg["car_width_cm"] / 2, self.cfg["wheelbase_cm"]
        s, c = np.sin(angle), np.cos(angle)
        return np.maximum.reduce([distance(x + f * s + r * c, y + f * c - r * s)
                                  for f in (0.0, front) for r in (-half, half)])

    def forward(self, distance, place, length):
        """The best drive forward: its largest distance of a wheel from the center line."""
        steps = np.arange(STEP, length, 2 * STEP)[:, None]
        turn = np.where(steps < self.switch, self._bend(self.first), self._bend(self.second)) * 2 * STEP
        angle = place[2] + np.cumsum(turn, 0)
        middle = angle - turn / 2
        x = place[0] + np.cumsum(np.sin(middle), 0) * 2 * STEP
        y = place[1] + np.cumsum(np.cos(middle), 0) * 2 * STEP
        return float(self._worst_wheel(distance, x, y, angle).max(0).min())

    def plan(self, road, place, stands, side):
        """(wheel, cm) of the best drive backward, or None when it is not needed or does not help.
        place: where a command sent now begins to work. stands: where the car will stand after
        a stop. side: of the next bend, +1 = right. Driving back turns the front into this bend."""
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(road, axis=0).T))]
        here = way[int(np.hypot(*(road - place[:2]).T).argmin())]
        front = self.cfg["wheelbase_cm"]
        length = min(self.cfg["reverse_ahead_cm"], way[-1] - here - front)
        if length < 12:                 # too little road is seen
            return None
        distance = distance_map(road)
        # Does a wheel cross the line soon, even with the best steering from now on?
        now = self.forward(distance, place, min(length, self.cfg["reverse_near_cm"]))
        if now <= self.limit:
            return None
        now, place = self.forward(distance, stands, length), stands
        best = None
        step = np.arange(1, self.cfg["reverse_max_cm"] + 0.1)[:, None] * STEP
        turns = -side * np.array([1.0, 0.75, 0.5])
        angle = place[2] - step * self._bend(turns)         # backward turns the other way
        middle = angle + STEP / 2 * self._bend(turns)
        x = place[0] - np.cumsum(np.sin(middle), 0) * STEP
        y = place[1] - np.cumsum(np.cos(middle), 0) * STEP
        # No wheel may leave the road, or go behind the part that is remembered
        known = np.minimum(y, y + front * np.cos(angle)) > road[:, 1].min()
        start = float(self._worst_wheel(distance, *(np.array([[v]]) for v in place)).max())
        safe = known & (self._worst_wheel(distance, x, y, angle) < max(self.limit, start + 0.2))
        safe = np.logical_and.accumulate(safe, 0)
        for i in range(3, len(step), 2):
            for j in np.flatnonzero(safe[i]):
                after = self.forward(distance, (x[i, j], y[i, j], angle[i, j]), length + step[i, 0])
                cost = after + 0.03 * step[i, 0]
                if best is None or cost < best[0]:
                    best = cost, 50 + 50 * float(turns[j]), float(step[i, 0]), after
        if best is None or best[3] > now - self.cfg["reverse_helps_cm"]:
            return None
        return best[1], best[2]


class Recovery:
    def __init__(self, cfg):
        self.cfg = cfg
        self.new_run()

    def new_run(self):
        self.active, self.gave_up, self.seen = False, False, 0
        self.count = 0              # recoveries that were started in this run
        self.side = 1               # +1: the road was last seen to the right
        self.planned = None         # (wheel, cm) of a planned drive backward
        self.back_cm_s = self.cfg["reverse_cm_s"]       # how fast it goes back, learned in this run
        self.moves = []             # [start time, seconds until it drives forward again, cm back] of each planned one

    def _parts(self):
        """(name, seconds, wheel, speed) of one try. side: +1 = the next bend, or the road, is to the right."""
        cfg = self.cfg
        toward = 50 + 50 * self.side
        # Driving backward turns the car the other way: the opposite wheel points the front to the road
        return [("back", cfg["recovery_back_s"], 100 - toward, -cfg["recovery_back_percent"]),
                ("look", cfg["recovery_look_s"], toward, 0.0),
                ("forward", cfg["recovery_forward_s"], toward, cfg["recovery_forward_percent"]),
                ("look", cfg["recovery_look_s"], toward, 0.0)]

    def start(self, time, side, way, planned=None, speed=0.0):
        self.active, self.seen, self.count, self.planned = True, 0, self.count + 1, planned
        self.side = 1 if side >= 0 else -1
        self.began = self.part_began = time
        self.number, self.way, self.more = 0, way, 0.0
        if planned:
            self.moves.append([time, None, 0.0])
            self.brake = max(speed or 0.0, 0.0) / self.cfg["reverse_brake_cm_s2"]
            self.farthest = way

    def watch(self, time, way, speed):
        """After a planned reverse: when does the car really drive forward again, and how far was it?"""
        if not self.moves or self.moves[-1][1] is not None:
            return
        began, _, back = self.moves[-1]
        self.farthest = max(self.farthest, way)
        back = self.moves[-1][2] = max(back, self.farthest - way)
        if time - began > 3 or (back > 0.5 and speed is not None and speed > 4 and time - began > self.cfg["delay_s"]):
            self.moves[-1][1] = time - began - self.cfg["delay_s"]      # the picture is that old
            if back > 1:
                real = self.back_cm_s * back / self.asked
                self.back_cm_s = float(np.clip(real, self.cfg["reverse_cm_s"] * 0.5, self.cfg["reverse_cm_s"] * 2.5))

    def _planned_move(self, seconds):
        """(wheel, speed) of the quick move, or None at its end."""
        cfg, (wheel, self.asked) = self.cfg, self.planned
        end = self.brake + self.asked / self.back_cm_s
        if seconds >= end + cfg["reverse_push_s"]:
            return None
        turned = self.brake * 0.8 <= seconds < end - cfg["reverse_wheel_early_s"]
        return (wheel if turned else 100 - wheel), \
            (-cfg["recovery_back_percent"] if seconds < end else cfg["reverse_push_percent"])

    def _drive_back(self, seconds, seen_cm, speed):
        """(Speed %, cm that the car will have driven back if it is stopped now).
        A strong push to start, then calmer. More power only if the car is seen to stand."""
        cfg = self.cfg
        delay, push, calm = cfg["delay_s"], cfg["recovery_push_s"], cfg["recovery_calm_percent"]
        percent = cfg["recovery_back_percent"]
        if seconds >= push:
            waiting = max(seconds - push - delay, 0.0) if seen_cm < 1 else 0.0
            self.more = max(self.more, waiting * cfg["recovery_more_per_s"])
            percent = min(calm + self.more, percent)
        # The picture does not show the last `delay` seconds. The motor also runs on a little
        now = max(-(speed or 0.0), cfg["recovery_calm_cm_s"])
        return -percent, seen_cm + now * (min(seconds, delay) + cfg["recovery_runs_on_s"])

    def update(self, sure, time, way, speed):
        """Returns (wheel, speed), or None when normal driving can continue.
        way: cm driven until this picture. speed: measured, cm/s, or None."""
        self.seen = self.seen + 1 if sure else 0
        if self.planned:
            move = self._planned_move(time - self.began)
            if move is None:                    # the camera and the speed control continue
                self.active, self.planned = False, None
            return move
        parts = self._parts()
        if self.seen >= self.cfg["recovery_sure_frames"]:
            self.active = False
            return None
        name, seconds, wheel, percent = parts[self.number % len(parts)]
        done = time - self.part_began >= seconds
        if name == "back":
            percent, driven = self._drive_back(time - self.part_began, self.way - way, speed)
            done |= driven >= self.cfg["recovery_back_cm"]
        if done:
            self.number, self.part_began, self.way, self.more = self.number + 1, time, way, 0.0
            _, _, wheel, percent = parts[self.number % len(parts)]
        if self.number >= len(parts) * self.cfg["recovery_tries"] \
                or time - self.began > self.cfg["recovery_max_s"]:
            self.active, self.gave_up = False, True
            return wheel, 0.0
        return wheel, percent
