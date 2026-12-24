"""Track image, exact geometry and race measurements."""
import math
from pathlib import Path

import cv2
import numpy as np

TRACKS = Path(__file__).resolve().parent / "tracks"


def read_image(path, flag=cv2.IMREAD_COLOR):
    """cv2.imread that also works when the folder name is not English."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python simulation/build_tracks.py")
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)


class Track:
    def __init__(self, name, cfg):
        self.name = name
        self.image = read_image(TRACKS / f"{name}.png")
        self.road = read_image(TRACKS / f"{name}_road.png", cv2.IMREAD_GRAYSCALE) > 0
        self.px_per_cm = self.image.shape[1] / cfg["width_cm"]
        center = np.load(TRACKS / f"{name}.npy")
        if cfg["reverse_direction"]:
            center = np.roll(center[::-1], 1, axis=0)
        self.center = center
        self.step_vec = np.roll(center, -1, 0) - center
        self.step_len = np.linalg.norm(self.step_vec, axis=1)
        self.s = np.r_[0, np.cumsum(self.step_len)[:-1]]
        self.length = float(self.step_len.sum())

    def gap(self, s1, s2):
        """Signed distance along the lap from s2 to s1, the short way round."""
        return (s1 - s2 + self.length / 2) % self.length - self.length / 2

    def locate(self, x, y, near_s=None, window=20.0):
        """Closest point on the center line: (s, offset). offset > 0 = right side."""
        rel = np.array([x, y]) - self.center
        t = np.clip((rel * self.step_vec).sum(1) / self.step_len ** 2, 0, 1)
        away = rel - t[:, None] * self.step_vec
        d = np.hypot(away[:, 0], away[:, 1])
        if near_s is not None:
            d = np.where(np.abs(self.gap(self.s, near_s)) < window, d, np.inf)
        i = int(d.argmin())
        dx, dy = self.step_vec[i]
        side = dx * rel[i, 1] - dy * rel[i, 0]
        return float(self.s[i] + t[i] * self.step_len[i]), math.copysign(float(d[i]), side)

    def on_road(self, x, y, near_s):
        """True on our road. A parallel road beyond a solid line does not count."""
        px, py = int(x * self.px_per_cm), int(y * self.px_per_cm)
        h, w = self.road.shape
        if not (0 <= px < w and 0 <= py < h and self.road[py, px]):
            return False
        return abs(self.gap(self.locate(x, y)[0], near_s)) < 25.0

    def pose_at(self, s):
        """Position and driving direction on the center line."""
        i = int(np.searchsorted(self.s, s % self.length, "right")) - 1
        j = (i + 8) % len(self.center)
        dx, dy = self.center[j] - self.center[i]
        return float(self.center[i][0]), float(self.center[i][1]), math.atan2(dy, dx)


class Referee:
    """Exact laps, times, off-track and distance from the center line."""

    def __init__(self, track, rules, x, y):
        self.track, self.rules = track, rules
        self.s, self.offset = track.locate(x, y)
        self.progress = track.gap(self.s, 0.0)   # total distance along the lap
        self.lap_start = None
        self.lap_clean = True
        self.laps = []                # [(lap time, clean?)]
        self.out = {"one_wheel": False, "whole_car": False}
        self.exits = {"one_wheel": 0, "whole_car": 0}
        self.out_time = {"one_wheel": 0.0, "whole_car": 0.0}
        self.offset_sum = self.offset_time = self.offset_max = 0.0
        self.trace = []               # [(place along the lap, distance from the center)]

    def update(self, car, dt):
        track, before = self.track, self.progress
        x, y = car.body_center()
        s, offset = track.locate(x, y, near_s=self.s)
        if abs(offset) > 12.0:                    # far away: search everywhere
            s, offset = track.locate(x, y)
            if abs(track.gap(s, self.s)) > 20.0:  # skipped a part of the track
                self.lap_clean = False
        self.progress += track.gap(s, self.s)
        self.s, self.offset = s, offset
        self.trace.append((s, offset))

        on = [track.on_road(*wheel, s) for wheel in car.wheels()]
        for rule, out in (("one_wheel", not all(on)), ("whole_car", not any(on))):
            self.exits[rule] += out and not self.out[rule]
            self.out_time[rule] += dt * out
            self.out[rule] = out
        if self.out[self.rules["off_track_rule"]]:
            self.lap_clean = False

        if car.speed > 0.5:
            if self.lap_start is None and self.rules["clock_start"] == "first_motion":
                self.lap_start = car.time - dt
            self.offset_sum += abs(offset) * dt
            self.offset_time += dt
            self.offset_max = max(self.offset_max, abs(offset))

        target = track.length * (len(self.laps) + 1)
        moved = self.progress - before
        if self.lap_start is None and before < 0 <= self.progress:
            self.lap_start = car.time
        if self.progress >= target and moved > 0:
            finish = car.time - dt * (self.progress - target) / moved
            self.laps.append((finish - self.lap_start, self.lap_clean))
            self.lap_start, self.lap_clean = finish, True

    def results(self):
        return {
            "laps": len(self.laps),
            "clean_laps": sum(clean for _, clean in self.laps),
            "lap_times_s": [round(t, 2) for t, _ in self.laps],
            "center_offset_cm": self.offset,
            "mean_distance_cm": self.offset_sum / self.offset_time if self.offset_time else 0.0,
            "max_distance_cm": self.offset_max,
            "out_now": dict(self.out),
            "exits": dict(self.exits),
            "out_time_s": {k: round(v, 2) for k, v in self.out_time.items()},
        }
