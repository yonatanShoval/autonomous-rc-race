"""Remembers the laps of this run, and uses the last laps to drive the next one better.

Nothing is known before the start and nothing is saved: lap 1 works on any track.

1. Where am I? In lap 1 remember the direction of the car at every cm that was driven
   (distance and turning come from the video, motion.py; driving back counts as minus).
   The lap is closed when the last 65 cm look like the first 65 cm, about one full turn
   later and near the same place on the map. From then on compare the last 40 cm
   with the remembered lap again and again, and correct the drift of the distance.
   When they do not fit, `place` is None and the car drives as in lap 1.
2. What went wrong? At every cm remember how far the car was from the center line.
   After the lap change the line we aim at a little to the other side, before that place.
3. How fast? `pace` is a factor for the speed: below 1 before inaccurate and difficult
   places, above 1 where the last lap was clean.
Every change is small in one lap and limited in total. Places where the car left the road,
or did not see it, teach nothing; they are only marked as difficult.
"""
from collections import deque

import numpy as np

FULL_TURN = 2 * np.pi


def smooth(values, cm):
    """Moving average around the lap; places without a value take it from their neighbors."""
    known = np.isfinite(values)
    if not known.any():
        return np.zeros(len(values))
    kernel = np.hanning(2 * int(cm) + 3)[1:-1]
    around = lambda v: np.convolve(np.r_[v[-len(kernel):], v, v[:len(kernel)]], kernel, "same")[len(kernel):-len(kernel)]
    weight = around(known.astype(float))
    return around(np.where(known, values, 0.0)) / np.maximum(weight, 0.3 * kernel.sum())


class LapMemory:
    def __init__(self, cfg, half_road):
        self.cfg, self.half_road = cfg, half_road
        self.new_run()

    def new_run(self):
        self.length = None          # of the lap in cm, None during lap 1
        self.place = None           # cm from the start of the lap, None = not sure
        self.guess = 0.0            # the same, also when not sure
        self.last_way = None
        self.first = {}             # lap 1: cm -> [direction, offset, time, x, y]
        self.now = {}               # the same for the current lap
        self.bends = {}             # lap 1: cm -> [sum of weights, sum of weight * curvature]
        self.recent = deque(maxlen=int(self.cfg["lap_compare_cm"]))     # (way, direction)
        self.unsure_cm = 0.0
        self.best_end = None        # (score, cm driven at its end, turning, cm driven when found) while closing lap 1
        self.lap_start, self.checked = None, 0
        self.laps = []              # {"time", "line", "left", "recoveries"} of each finished lap
        self.errors = {"line": 0, "left": 0, "recoveries": 0}
        self.on_line = self.outside = False

    # ---------- every picture ----------
    def update(self, time, way, place, offset, speed):
        """way: cm driven. place: (x, y, direction) of the car in the map of motion.py.
        offset: cm from the center line, right is positive, or None when the road is lost."""
        if self.last_way is None:
            if speed <= 0:
                return
            self.last_way, self.start_way, self.lap_start = way, way, time
        moved, self.last_way = way - self.last_way, way
        self._count_errors(offset)
        cell = int(way - self.start_way)
        x, y, direction = (float(v) for v in place)
        while self.recent and self.recent[-1][0] > way:
            self.recent.pop()                       # driving back: this part is driven again
        if not self.recent or way >= self.recent[-1][0] + 1:
            self.recent.append((way, direction))
        if self.length is None:
            self.first[cell] = [direction, self._valid(offset), time, x, y]
            if moved > 0:
                self._try_to_close(way, time)
            return
        self.guess += moved
        if self.guess >= self.length:
            self._finish_lap(time)
        self._find_place(moved)
        if self.place is not None and 0 <= self.guess < self.length:
            self.now[int(self.guess)] = [direction, self._valid(offset), time, x, y]

    def _valid(self, offset):
        """Beyond the edge the distance is not exact, but its side is right."""
        if offset is None:
            return np.nan
        if abs(offset) > 1.4 * self.half_road:
            return np.inf                           # a difficult place, but teaches no direction
        return float(np.clip(offset, -self.half_road, self.half_road))

    def _count_errors(self, offset):
        wheel_on_line = self.half_road - self.cfg["car_width_cm"] / 2
        on_line = offset is not None and abs(offset) > wheel_on_line + (0 if not self.on_line else -0.5)
        outside = offset is None or abs(offset) > self.half_road
        self.errors["line"] += on_line and not self.on_line
        self.errors["left"] += outside and not self.outside
        self.on_line, self.outside = on_line, outside

    def recovered(self):
        """A recovery begins here: a difficult place."""
        self.errors["recoveries"] += 1
        cells = self.first if self.length is None else self.now
        here = self.last_way - self.start_way if self.length is None else self.guess
        for cell in range(int(here) - 6, int(here) + 6):
            old = cells.get(cell, [np.nan] * 5)
            cells[cell] = [old[0], np.inf, *old[2:]]

    def see_bends(self, away, bends, weights):
        """Lap 1: the curvature of the road at these distances ahead, as seen by the camera."""
        if self.length is not None or self.last_way is None:
            return
        for cell, bend, weight in zip((self.last_way - self.start_way + away).astype(int), bends, weights):
            old = self.bends.setdefault(int(cell), [0.0, 0.0])
            old[0] += weight
            old[1] += weight * bend

    # ---------- where am I ----------
    def _difference(self, start):
        """How different the last part is from the remembered road that ends at each of `start`."""
        way, direction = np.array(self.recent).T
        cells = np.asarray(start)[:, None] + (way - way[-1])
        old = np.interp(cells % self.length, np.arange(len(self.road)), self.road) \
            + self.turn * np.floor(cells / self.length)
        d = direction - old
        d -= np.median(d, 1)[:, None]
        return np.sqrt((np.minimum(np.abs(d), 1) ** 2).mean(1))

    def _try_to_close(self, way, time):
        """Lap 1: does the last part look like the beginning, one full turn later?"""
        # The video measures the turning up to 15% too large, but almost never too small.
        # So one bend missing (-1.6) is a similar part of the same lap, not the end.
        cfg, driven = self.cfg, way - self.start_way
        if driven < cfg["lap_shortest_cm"] or int(driven) == self.checked:
            return
        self.checked = int(driven)                  # once for every cm
        count = int(cfg["lap_compare_cm_first"])
        end = driven - count                        # the last part begins here
        if end < cfg["lap_shortest_cm"]:
            return
        cells = np.array(sorted(c for c in self.first if np.isfinite(self.first[c][0]) and 0 <= c <= driven))
        known, x, y = (np.array([self.first[c][k] for c in cells]) for k in (0, 3, 4))
        d = np.interp(end + np.arange(count), cells, known) - np.interp(np.arange(count), cells, known)
        turn = np.median(d)
        difference = np.sqrt((np.minimum(np.abs(d - turn), 1) ** 2).mean())
        more = abs(turn) - FULL_TURN
        away = np.hypot(np.interp(end, cells, x) - x[0], np.interp(end, cells, y) - y[0])
        if difference < cfg["lap_max_difference_first"] and -0.7 < more < cfg["lap_turn_error"] \
                and away < cfg["lap_away_share"] * end:
            score = difference + 0.25 * abs(more - 0.4)
            if self.best_end is None or score < self.best_end[0]:
                self.best_end = (score, end, np.sign(turn), driven, difference)
        # A clear match ends the lap soon. An unclear one waits: a better one may come
        if self.best_end is not None and driven > self.best_end[3] + (4 if self.best_end[4] < 0.2 else 25):
            self._close(time)

    def _close(self, time):
        _, end, turn = self.best_end[:3]
        self.length = float(end)
        count = int(np.ceil(self.length))
        table = np.full((count, 5), np.nan)
        for cell, values in self.first.items():
            if 0 <= cell < count:
                table[cell] = values
        good = np.isfinite(table[:, 0])
        self.road = np.interp(np.arange(count), np.flatnonzero(good), table[good, 0])
        self.turn = FULL_TURN * turn
        # The end and the beginning must fit: spread the error of the measured angle over the lap
        error = self.road[-1] - self.road[0] - self.turn
        self.road = self.road - (error if abs(error) < 1.3 else 0) * np.arange(count) / count
        self.guess = self.last_way - self.start_way - end            # already this far in lap 2
        # What was driven after the end belongs to lap 2
        self.now = {c - count: v for c, v in self.first.items() if count <= c < count + self.guess}
        end_time = self.first.get(count, self.first.get(count - 1, [0, 0, time]))[2]
        self.shift, self.pace = np.zeros(count), np.ones(count)
        self.laps.append({"time": end_time - self.lap_start, **self.errors})
        self.lap_start, self.errors = end_time, dict.fromkeys(self.errors, 0)
        self._racing_line(count)
        self._learn(table)
        self.first = {}

    def _racing_line(self, count):
        """The curvature of the whole lap, and the line with the widest bends inside the road:
        in on the outer side, touch the inner side, out on the outer side."""
        weight, total = np.zeros(count), np.zeros(count)
        for cell, (w, b) in self.bends.items():
            if cell >= 0:                           # after the end of lap 1: the beginning again
                weight[cell % count] += w
                total[cell % count] += b
        self.bend = smooth(np.where(weight > 0, total / np.maximum(weight, 1e-6), np.nan), 2)
        self.line = np.zeros(count)
        most = self.cfg["racing_line_cm"]
        if not self.cfg["use_racing_line"]:
            return
        # Curvature of a line that is n cm to the right of the center: bend + bend^2 * n + n''
        one = np.eye(count)
        change = np.roll(one, 1, 1) - 2 * one + np.roll(one, -1, 1) + np.diag(self.bend ** 2)
        limit, power, n = np.full(count, 1e-6), np.ones(count), np.zeros(count)
        for _ in range(25):                         # the sharpest places count most
            n = np.linalg.solve(change.T @ (power[:, None] * change) + np.diag(limit), -change.T @ (power * self.bend))
            limit = np.clip(limit * np.where(np.abs(n) > most, 2.5, 0.7), 1e-7, 10)
            power = 0.5 * power + 0.5 * (1 + (np.abs(self.bend + change @ n) / 0.06) ** 4)
        self.line = np.clip(n, -most, most)
        self.bend = smooth(self.bend + change @ self.line, 2)

    def _find_place(self, moved):
        cfg = self.cfg
        if len(self.recent) < self.recent.maxlen:
            return
        shifts = np.arange(-cfg["lap_search_cm"], cfg["lap_search_cm"] + 1, 1.0)
        difference = self._difference(self.guess - (self.last_way - self.recent[-1][0]) + shifts)
        best = int(difference.argmin())
        if difference[best] < cfg["lap_max_difference"]:
            self.unsure_cm = 0.0
            # On a straight all places look the same: correct only as much as the road tells
            clear = min(difference[0], difference[-1]) - difference[best]
            share = np.clip(clear / 0.1, 0, 1) * min(max(moved, 0) / 5, 1)
            self.guess += share * shifts[best]
            self.place = self.guess % self.length
            return
        self.unsure_cm += abs(moved)
        self.place = None
        if self.unsure_cm > 10:                     # search the whole lap
            places = np.arange(0, self.length, 2.0)
            difference = self._difference(places)
            best = int(difference.argmin())
            away = np.abs((places - places[best] + self.length / 2) % self.length - self.length / 2)
            if difference[best] < 0.7 * cfg["lap_max_difference"] \
                    and difference[away > 20].min() > 1.6 * difference[best]:
                self.guess, self.unsure_cm = places[best], 0.0

    # ---------- learning ----------
    def _finish_lap(self, time):
        self.guess -= self.length
        self.laps.append({"time": time - self.lap_start, **self.errors})
        self.lap_start, self.errors = time, dict.fromkeys(self.errors, 0)
        table = np.full((len(self.road), 5), np.nan)
        for cell, values in self.now.items():
            if 0 <= cell < len(table):
                table[cell] = [np.nan if v is None else v for v in values]
        self.now = {}
        self._learn(table)

    def _learn(self, table):
        """table: one row per cm: direction, offset, time, x, y."""
        cfg, count = self.cfg, len(table)
        offset = table[:, 1]
        # The car reacts late, so move the correction to earlier places
        wanted = self.line if len(self.laps) > 1 else 0.0        # lap 1 was driven in the middle
        error = np.roll(smooth(np.where(np.isfinite(offset), offset - wanted, np.nan), 5), -int(cfg["lap_early_cm"]))
        step = np.clip(cfg["lap_gain"] * error, -cfg["lap_shift_step_cm"], cfg["lap_shift_step_cm"])
        nothing = ~np.isfinite(offset)                  # left the road, or not seen: learn nothing
        step[np.roll(nothing, -int(cfg["lap_early_cm"]))] = 0
        self.shift = np.clip(self.shift - step, -cfg["lap_shift_max_cm"], cfg["lap_shift_max_cm"])
        self.shift = smooth(self.shift, 3)

        # Not seen: neither good nor bad. Infinite: a difficult place
        size = np.where(np.isnan(offset), cfg["lap_good_cm"], np.abs(offset))
        worst = size[(np.arange(count)[:, None] + np.arange(-3, int(cfg["lap_brake_cm"]) + 1)) % count].max(1)
        change = cfg["lap_pace_step"] * ((worst < cfg["lap_good_cm"]) * 1.0 - (worst > cfg["lap_bad_cm"]))
        self.pace = np.clip(self.pace + change, cfg["lap_pace_min"], cfg["lap_pace_max"])

    # ---------- for the controller ----------
    def aim_shift(self, ways):
        """How far to move the line to the right, at these distances (cm) ahead of the car."""
        if self.place is None:
            return np.zeros(len(ways))
        most = self.cfg["lap_shift_max_cm"]
        return np.interp((self.place + np.maximum(ways, 0)) % self.length, np.arange(len(self.shift)), np.clip(self.line + self.shift, -most, most))

    def ahead(self, count=60):
        """(cm ahead, curvature, speed factor) of the next part of the lap, or None."""
        if self.place is None:
            return None
        away = np.arange(count)
        cells = (int(self.place) + away) % len(self.pace)
        return away.astype(float), self.bend[cells], self.pace[cells]

    def drift(self, begin, end, radius):
        """(cm to the outer side, side of the bend) for a car that turns the wheel fully from the
        beginning of a too sharp bend, at `end` cm ahead of the place now. None = no such bend.
        radius(right): the smallest circle of the car. In lap 1 from the bends seen so far."""
        away = np.arange(int(begin), int(end) + 1)
        if self.length is None:
            here = int(self.last_way - self.start_way)
            bends = np.array([b / w if w else 0.0 for w, b in (self._seen(here + a) for a in away)])
        elif self.place is None:
            return None
        else:
            bends = self.bend[(int(self.place) + away) % len(self.bend)]
        out = lean = 0.0
        # A noisy map can look like a sharp bend for a few cm. Most of the last part must be sharp
        if np.median(np.abs(bends[-20:])) < 0.88 / radius(bends[-20:].sum() > 0):
            return None
        side = 1 if bends[-6:].sum() > 0 else -1
        most = 1 / radius(side > 0)
        for bend in bends * side * self.cfg["drift_scale"]:     # the map makes the sharpest places a little flatter
            lean += bend - most             # the direction of the car falls behind the road
            out += np.sin(min(lean, 1.0)) if lean > 0 else 0.0
            if lean <= 0:                   # it can follow: the camera brings it back to the middle
                lean, out = 0.0, max(out - 0.25, 0.0)
        return (float(out), side) if out > 0 else None

    def _seen(self, cell):
        """Lap 1: the sums for the curvature around this cm."""
        near = [self.bends[c] for c in (cell - 1, cell, cell + 1) if c in self.bends]
        return (sum(v[0] for v in near), sum(v[1] for v in near)) if near else (0.0, 0.0)

    def bend_at(self, away, half):
        """Curvature of the road `away` cm ahead of the car, from the map of lap 1, averaged
        over +-half cm. None when the place in the lap is not known."""
        if self.place is None or self.length is None:
            return None
        cells = np.arange(-half, half + 0.1, 1.0) + self.place + away
        return float(np.interp(cells % self.length, np.arange(len(self.bend)), self.bend).mean())

    def speed_factor(self):
        """How much faster (above 1) or slower than in lap 1 to drive at this place."""
        return 1.0 if self.place is None else float(self.pace[int(self.place) % len(self.pace)])

    def summary(self, time=None):
        """Lines of text: time, errors and recoveries of each lap."""
        lines = [f"{'lap':>4} {'time':>7} {'wheel on line':>14} {'left road/lost':>15} {'recoveries':>11}"]
        laps = list(self.laps)
        if time is not None and self.lap_start is not None:
            laps.append({"time": time - self.lap_start, **self.errors, "open": True})
        for i, lap in enumerate(laps):
            end = "  (not finished)" if lap.get("open") else ""
            lines.append(f"{i + 1:>4} {lap['time']:>6.1f}s {lap['line']:>14} {lap['left']:>15} {lap['recoveries']:>11}{end}")
        return "\n".join(lines)
