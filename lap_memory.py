"""Remembers the laps of this run, and uses the last laps to drive the next one better.

Nothing is known before the start and nothing is saved: lap 1 works on any track.

1. Where am I? In lap 1 remember the direction of the road at every cm that was driven
   (distance and turning come from the video, motion.py). The lap is closed when the last
   part looks like the beginning (up to behind the first bend), one full turn later. From then on compare the last 40 cm
   with the remembered lap again and again, and correct the drift of the distance.
   When they do not fit, `place` is None and the car drives as in lap 1.
2. What went wrong? At every cm remember how far the car was from the center line.
   After the lap change the line we aim at a little to the other side, before that place.
3. How fast? Slower before inaccurate and difficult places, faster where the road is
   straight and the last lap was clean.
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
        self.first = {}             # lap 1: cm -> [road direction, offset, time, wheel, speed]
        self.now = {}               # the same for the current lap
        self.recent = deque(maxlen=int(self.cfg["lap_compare_cm"]))     # (way, road direction)
        self.unsure_cm = 0.0
        self.best_end = None        # (difference, cm driven at its end, direction) while closing lap 1
        self.lap_start, self.checked = None, 0
        self.laps = []              # {"time", "line", "left", "recoveries"} of each finished lap
        self.errors = {"line": 0, "left": 0, "recoveries": 0}
        self.on_line = self.outside = False

    # ---------- every picture ----------
    def update(self, time, way, direction, offset, wheel, speed):
        """way: cm driven. direction: of the road at the car, in the map, radians, or None.
        offset: cm from the center line, right is positive, or None when the road is lost."""
        if self.last_way is None:
            if speed <= 0:
                return
            self.last_way, self.start_way, self.lap_start = way, way, time
        moved, self.last_way = way - self.last_way, way
        self._count_errors(offset)
        cell = int(way - self.start_way)
        if direction is not None and (not self.recent or way >= self.recent[-1][0] + 1):
            self.recent.append((way, direction))
        if self.length is None:
            valid = offset is not None and abs(offset) <= self.half_road
            self.first[cell] = [np.nan if direction is None else direction, offset if valid else np.nan,
                                time, wheel, speed]
            if moved > 0:
                self._try_to_close(way, time)
            return
        self.guess += moved
        if self.guess >= self.length:
            self._finish_lap(time)
        self._find_place(moved)
        if self.place is not None and 0 <= self.guess < self.length:
            valid = offset is not None and abs(offset) <= self.half_road
            self.now[int(self.guess)] = [direction, offset if valid else np.nan, time, wheel, speed]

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
        for cell in range(int(here) - 12, int(here) + 6):
            old = cells.get(cell, [np.nan] * 5)
            cells[cell] = [old[0], np.nan, *old[2:]]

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
        cfg, driven = self.cfg, way - self.start_way
        if driven < cfg["lap_shortest_cm"] or int(driven) == self.checked:
            return
        self.checked = int(driven)                  # once for every cm
        cells = np.array(sorted(c for c in self.first if np.isfinite(self.first[c][0])))
        known = np.array([self.first[c][0] for c in cells])
        # A straight looks like any other straight: compare up to behind the first bend
        begin = np.interp(np.arange(0, cfg["lap_shortest_cm"]), cells, known)
        turned = np.abs(begin - np.median(begin[:10])) > 0.8
        count = max(int(cfg["lap_compare_cm"]), int(turned.argmax()) + 8 if turned.any() else len(begin))
        begin = begin[:count]
        if driven < cfg["lap_shortest_cm"] + count:
            return
        end = driven - count                        # the last part begins here
        d = np.interp(end + np.arange(count), cells, known) - begin
        turn = np.median(d)
        difference = np.inf
        if abs(abs(turn) - FULL_TURN) < cfg["lap_turn_error"]:
            difference = np.sqrt((np.minimum(np.abs(d - turn), 1) ** 2).mean())
        if difference < cfg["lap_max_difference"] and (self.best_end is None or difference < self.best_end[0]):
            self.best_end = (difference, end, np.sign(turn))
        elif self.best_end is not None and end > self.best_end[1] + 6:
            self._close(time)

    def _close(self, time):
        _, end, turn = self.best_end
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
        self.road = self.road - (error if abs(error) < 1 else 0) * np.arange(count) / count
        self.guess = self.last_way - self.start_way - end            # already this far in lap 2
        # What was driven after the end belongs to lap 2
        self.now = {c - count: v for c, v in self.first.items() if count <= c < count + self.guess}
        end_time = self.first.get(count, self.first.get(count - 1, [0, 0, time]))[2]
        self.shift, self.faster = np.zeros(count), np.zeros(count)
        self.laps.append({"time": end_time - self.lap_start, **self.errors})
        self.lap_start, self.errors = end_time, dict.fromkeys(self.errors, 0)
        self._learn(table)
        self.first = {}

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
        """table: one row per cm: direction, offset, time, wheel, speed."""
        cfg, count = self.cfg, len(table)
        offset = table[:, 1]
        # The car reacts late, so move the correction to earlier places
        error = np.roll(smooth(offset, 5), -int(cfg["lap_early_cm"]))
        step = np.clip(cfg["lap_gain"] * error, -cfg["lap_shift_step_cm"], cfg["lap_shift_step_cm"])
        nothing = np.isnan(offset)                  # left the road, or not seen: learn nothing
        step[np.roll(nothing, -int(cfg["lap_early_cm"]))] = 0
        self.shift = np.clip(self.shift - step, -cfg["lap_shift_max_cm"], cfg["lap_shift_max_cm"])
        self.shift = smooth(self.shift, 3)

        bend = np.abs(np.gradient(np.unwrap(np.r_[self.road, self.road[:1] + self.turn])))[:-1]
        size = np.where(nothing, np.inf, np.abs(offset))
        ahead = np.arange(-3, int(cfg["lap_brake_cm"]) + 1)
        window = (np.arange(count)[:, None] + ahead) % count
        worst = size[window].max(1)
        straight = smooth(bend, 4)[window].max(1) < cfg["lap_straight_bend"]
        fast = straight & (worst < cfg["lap_good_cm"])
        slow = worst > cfg["lap_bad_cm"]
        change = cfg["lap_speed_step"] * (fast.astype(float) - slow)
        self.faster = np.clip(self.faster + change, -cfg["lap_slower_max"], cfg["lap_faster_max"])

    # ---------- for the controller ----------
    def aim_shift(self, ways):
        """How far to move the line to the right, at these distances (cm) ahead of the car."""
        if self.place is None:
            return np.zeros(len(ways))
        return np.interp((self.place + np.maximum(ways, 0)) % self.length, np.arange(len(self.shift)), self.shift)

    def speed(self, ahead_cm=0.0):
        """Speed % for this place."""
        careful = self.cfg["lap_careful_speed"]
        if self.place is None:
            return careful
        return careful + float(self.faster[int(self.place + ahead_cm) % len(self.faster)])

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
