"""Gets the car back when the road is lost, in a short time and with a few tries.

  stop -> short strong pulse backward -> stand still and look -> slowly forward, toward the
  side where the road was last seen -> stand still and look -> the next try

It ends as soon as the road is seen reliably in a few pictures in a row, in any part.
The picture is 0.4 s old, so the pulse is limited by time and by distance.
Speed below 0 means backward.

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

    def plan(self, road, place):
        """(wheel, cm) of the best drive backward, or None when it is not needed or does not help."""
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(road, axis=0).T))]
        here = way[int(np.hypot(*(road - place[:2]).T).argmin())]
        front = self.cfg["wheelbase_cm"]
        length = min(self.cfg["reverse_ahead_cm"], way[-1] - here - front)
        if length < 12:                 # too little road is seen
            return None
        distance = distance_map(road)
        now = self.forward(distance, place, length)
        if now <= self.limit:
            return None
        best = None
        step = np.arange(1, self.cfg["reverse_max_cm"] + 0.1)[:, None] * STEP
        turns = np.linspace(-1, 1, 5)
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

    def _parts(self):
        """(name, seconds, wheel, speed) of one try."""
        cfg = self.cfg
        if self.planned:
            return [("stop", cfg["recovery_look_s"], self.planned[0], 0.0),
                    ("back", cfg["recovery_back_s"], self.planned[0], -cfg["recovery_back_percent"]),
                    ("look", cfg["recovery_look_s"], 100 - self.planned[0], 0.0)]
        toward = 50 + 50 * self.side
        # Driving backward turns the car the other way: the opposite wheel points the front to the road
        return [("back", cfg["recovery_back_s"], 100 - toward, -cfg["recovery_back_percent"]),
                ("look", cfg["recovery_look_s"], toward, 0.0),
                ("forward", cfg["recovery_forward_s"], toward, cfg["recovery_forward_percent"]),
                ("look", cfg["recovery_look_s"], toward, 0.0)]

    def start(self, time, side, way, planned=None):
        self.active, self.seen, self.count, self.planned = True, 0, self.count + 1, planned
        self.side = 1 if side >= 0 else -1
        self.began = self.part_began = time
        self.number, self.way, self.more = 0, way, 0.0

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
        parts = self._parts()
        if self.planned and self.number >= len(parts):
            self.planned, self.number, self.part_began = None, 0, time      # done
            if sure:
                self.active = False
                return None
            parts = self._parts()
        if not self.planned and self.seen >= self.cfg["recovery_sure_frames"]:
            self.active = False
            return None
        name, seconds, wheel, percent = parts[self.number % len(parts)]
        done = time - self.part_began >= seconds
        if name == "back":
            percent, driven = self._drive_back(time - self.part_began, self.way - way, speed)
            done |= driven >= (self.planned[1] if self.planned else self.cfg["recovery_back_cm"])
        if done:
            self.number, self.part_began, self.way, self.more = self.number + 1, time, way, 0.0
            if self.planned and self.number >= len(parts):
                return wheel, 0.0           # the next picture decides
            _, _, wheel, percent = parts[self.number % len(parts)]
        if self.number >= len(parts) * self.cfg["recovery_tries"] \
                or time - self.began > self.cfg["recovery_max_s"]:
            self.active, self.gave_up = False, True
            return wheel, 0.0
        return wheel, percent
