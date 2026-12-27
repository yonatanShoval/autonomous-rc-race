"""Finds the center line and both edges of the road the car is standing on.

Steps for each frame:
1. Bird's-eye view: see the ground from above.
2. Marks: pixels that are clearly darker (or lighter) than the road.
3. Sort the marks: short separate pieces are dashes, the rest limits the road.
4. Search: grow many possible center lines from the car forward and keep the
   one that fits the dashes, both edges and the previous frame best.
5. Confidence: how much of the chosen line is really supported by marks.

Ground distances inside this file are in bird's-eye pixels.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

ROAD = 100                  # road width in bird's-eye pixels, after calibration
FIRST_SCALE = 24.0          # pixels per camera height, used only while calibrating
VIEW_W, VIEW_H = 340, 240   # bird's-eye image size
CAR_X, CAR_Y = VIEW_W / 2, VIEW_H + 25   # the camera is just below the image


@dataclass
class Lane:
    confidence: float = 0.0
    source: str = "none"        # dashes / two edges / one edge / memory / none
    center: np.ndarray = None   # points (x, y) in the bird's-eye view, near to far
    left: np.ndarray = None     # same, None where the edge was not seen
    right: np.ndarray = None
    known_from: int = 0         # points of `center` before this one were not seen: straight continuation
    seen: tuple = (0.0, 0.0, 0.0)   # share of the line with dashes, left, right
    horizon: float = 0.0
    calibrated: bool = False    # True once the road width is known
    debug: dict = field(default_factory=dict)


class BirdsEye:
    """Converts between the camera image and the ground.
    Lens formula (same as in the simulation): straight = seen * (1 + k1 * seen^2)."""

    def __init__(self, width, height, camera, scale=FIRST_SCALE):
        self.w, self.h = width, height
        self.f, self.k1 = camera["focal_px"], camera["distortion_k1"]
        self.scale = scale      # bird's-eye pixels per camera height
        self.maps = {}

    def to_image(self, points, horizon):
        """Bird's-eye points -> camera image points."""
        p = np.asarray(points, np.float32)
        side = (p[..., 0] - CAR_X) / self.scale
        ahead = (CAR_Y - p[..., 1]) / self.scale
        seen = (horizon - (self.h - 1) / 2) / self.f
        tilt = np.arctan(seen * (1 + self.k1 * seen * seen))
        depth = np.maximum(ahead * np.cos(tilt) - np.sin(tilt), 0.05)
        u = side / depth
        v = (np.cos(tilt) + ahead * np.sin(tilt)) / depth
        straight = np.sqrt(u * u + v * v) + 1e-6
        r = np.minimum(straight, 1.5)
        for _ in range(6):      # solve the lens formula for "seen"
            r = r - (r + self.k1 * r ** 3 - straight) / (1 + 3 * self.k1 * r * r)
        s = r / straight * self.f
        return np.stack([u * s + (self.w - 1) / 2, v * s + (self.h - 1) / 2], -1).astype(np.float32)

    def warp(self, image, horizon):
        key = int(round(horizon / 2))
        if key not in self.maps:
            gx, gy = np.meshgrid(np.arange(VIEW_W), np.arange(VIEW_H))
            m = self.to_image(np.stack([gx, gy], -1), key * 2)
            visible = ((m[..., 0] > 2) & (m[..., 0] < self.w - 3) &
                       (m[..., 1] < self.h - 3)).astype(np.uint8)
            self.maps[key] = (*cv2.convertMaps(m, None, cv2.CV_16SC2),
                              cv2.erode(visible, np.ones((5, 5), np.uint8)) > 0)
        a, b, visible = self.maps[key]
        return cv2.remap(image, a, b, cv2.INTER_LINEAR), visible


class HorizonTracker:
    """The car rocks, so the horizon moves up and down. Follow the vertical
    motion of the room behind the track and slowly return to the normal row."""

    def __init__(self, normal):
        self.normal, self.offset, self.previous = normal, 0.0, None
        self.window = cv2.createHanningWindow((106, 60), cv2.CV_32F)

    def update(self, image):
        small = cv2.resize(image[:240], (106, 60), interpolation=cv2.INTER_AREA)
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.previous is not None:
            (_, dy), quality = cv2.phaseCorrelate(self.previous, small, self.window)
            step = dy * 4 if quality > 0.15 and abs(dy) < 8 else 0.0
            self.offset = float(np.clip(0.93 * (self.offset + step), -20, 60))
        self.previous = small
        return self.normal + self.offset

    def correct(self, error):
        self.offset = float(np.clip(self.offset - 0.3 * np.clip(error, -12, 12), -25, 60))


class LaneDetector:
    STEPS = 28
    BEAM = 110          # candidate lines kept after each step
    BEAM_START = 900    # more at first, while still over ground the camera cannot see
    BEND_COST, WOBBLE_COST = 0.1, 0.1
    BENDS = np.array([0, -1, 1, -2, 2, -3.5, 3.5], np.float32)   # 1/road width

    def __init__(self, config):
        self.cfg = config
        track = config["track"]
        self.view = BirdsEye(config["frame_width"], config["frame_height"], config["camera"])
        self.horizon = HorizonTracker(config["camera"]["horizon_row"])
        self.beam = self.BEAM_START, self.BEAM      # smaller after the calibration, it saves about 7 ms
        self.polarity = {"auto": 0, "dark": -1, "light": 1}[track["line_polarity"]]
        width = track["road_width_in_camera_heights"]
        self.calibrated = width != "auto"
        if self.calibrated:
            self.view.scale = ROAD / width
        self.votes, self.width_checks, self.frames_seen = [], ([], []), 0
        # Marks close to the car count more than far ones
        gx, gy = np.meshgrid(np.arange(0, VIEW_W, 2), np.arange(0, VIEW_H, 2))
        distance = np.hypot(gx - CAR_X, gy - CAR_Y) / ROAD
        self.nearness = np.clip(1.6 - 0.6 * distance, 0.25, 1).astype(np.float32)
        self.table = np.zeros(400000, np.int64)
        self.road_level = self.contrast = None
        self.previous = None        # last reliable center line
        self.lost = 0

    def prepare(self):
        """While the car stands: compute one more map for another horizon row. A new map takes
        about 30 ms, and while driving this would delay the steering."""
        if self.calibrated:
            normal = int(round(self.horizon.normal / 2))
            for key in sorted(range(normal - 10, normal + 16), key=lambda k: abs(k - normal)):
                if key not in self.view.maps:
                    self.view.warp(np.zeros((self.view.h, self.view.w, 3), np.uint8), key * 2)
                    return

    # ---------- marks ----------
    def _find_marks(self, top, visible):
        value = cv2.max(cv2.max(top[..., 0], top[..., 1]), top[..., 2])
        value = cv2.GaussianBlur(value, (3, 3), 0)
        near = value[130:, 90:250][visible[130:, 90:250]]
        level = float(np.median(near))
        kernel = np.ones((23, 23), np.uint8)
        polarity = self.polarity
        if polarity == 0:       # calibration: are the marks lighter or darker than the road?
            low, high = np.percentile(near, [1, 99])
            self.votes.append((high - level) - (level - low))
            polarity = 1 if np.sum(self.votes) > 0 else -1
            if len(self.votes) >= self.cfg["track"]["calibration_frames"]:
                self.polarity = polarity
        thin = cv2.morphologyEx(value, cv2.MORPH_TOPHAT if polarity > 0 else cv2.MORPH_BLACKHAT, kernel)
        if self.road_level is None:
            self.road_level = level
        # The nearest ground is normally road; ignore it when it suddenly is not.
        if abs(level - self.road_level) < 45:
            self.road_level += 0.2 * (level - self.road_level)
        strength = float(np.percentile(thin[::3, ::3][visible[::3, ::3]], 98))
        self.contrast = strength if self.contrast is None else self.contrast + 0.1 * (strength - self.contrast)
        limit = max(18.0, 0.45 * self.contrast)
        far = (value.astype(np.float32) - self.road_level) * polarity
        marks = ((thin > limit) | (far > max(limit, 40))) & visible
        road_share = float(np.mean(np.abs(near - self.road_level) < limit))
        return marks.astype(np.uint8), road_share

    def _long_dashes(self, labels, stats, area, size, w, visible):
        """Some boards have dashes longer than usual. A road limit goes on until the border of
        the picture; a long dash is a thin mark that ends inside it. Next to the car it may
        also begin at the border, because the camera does not see the ground there."""
        long = (size >= 0.42 * w) & (size < 0.85 * w) & (area < 0.10 * w * w) & (area >= 12)
        long[0] = False
        if not long.any():
            return long
        border = cv2.erode(visible.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) == 0
        ys, xs = np.nonzero(border & long[labels])
        ahead = CAR_Y - ys > 0.95 * w           # not the near border
        aside = np.abs(xs - CAR_X) > 0.42 * w
        long[np.unique(labels[ys, xs][ahead | aside])] = False
        return long

    def _sort_marks(self, marks, w, visible=None):
        """Split marks into dashes (with their direction) and road limits.
        The result is half size, which is enough for the search."""
        n, labels, stats, _ = cv2.connectedComponentsWithStats(marks)
        area = stats[:, cv2.CC_STAT_AREA]
        size = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        small = (area >= 12) & (size < 0.42 * w) & (area < 0.045 * w * w)
        small[0] = False
        if visible is not None and self.cfg["detector"].get("long_dashes"):
            small |= self._long_dashes(labels, stats, area, size, w, visible)
        ys, xs = np.nonzero(small[labels])
        ids = labels[ys, xs]
        count = np.maximum(np.bincount(ids, minlength=n), 1)
        mean = lambda v: np.bincount(ids, v, n) / count
        mx, my = mean(xs), mean(ys)
        a, b = mean(xs * xs) - mx * mx, mean(ys * ys) - my * my
        c = mean(xs * ys) - mx * my
        small &= ~self._striped_barriers(small, area, mx, my, a, b, c, w)
        total = a + b + 1e-3        # (cos, sin) of twice the angle: a line has no sign
        along = np.stack([small, small * (a - b) / total, small * 2 * c / total], -1).astype(np.float32)
        half = (VIEW_W // 2, VIEW_H // 2)
        dash = cv2.resize(along[labels], half, interpolation=cv2.INTER_AREA)
        dash = cv2.GaussianBlur(dash, (0, 0), 0.015 * w) * 1.6
        limits = ((~small)[labels] & (marks > 0)).astype(np.float32)
        limits = cv2.resize(limits, half, interpolation=cv2.INTER_AREA)
        limits = np.minimum(cv2.GaussianBlur(limits, (0, 0), 0.02 * w) * 1.8, 1)
        return dash, limits

    @staticmethod
    def _striped_barriers(small, area, mx, my, a, b, c, w):
        """Dashes follow one another; the stripes of a painted barrier lie side
        by side. Such a row of solid parallel stripes is a road limit."""
        spread = 12 * np.sqrt(np.maximum(a * b - c * c, 0)) + 1     # area of a full rectangle
        ids = np.flatnonzero(small & (area > 0.8 * spread) & (area > 0.003 * w * w))
        found = np.zeros(len(small), bool)
        if len(ids) < 3:
            return found
        angle = 0.5 * np.arctan2(2 * c[ids], (a - b)[ids])
        dx, dy = mx[ids] - mx[ids][:, None], my[ids] - my[ids][:, None]
        along = np.abs(dx * np.cos(angle)[:, None] + dy * np.sin(angle)[:, None])
        across = np.abs(dy * np.cos(angle)[:, None] - dx * np.sin(angle)[:, None])
        beside = (np.cos(2 * (angle - angle[:, None])) > 0.6) & \
                 (along < 0.08 * w) & (across > 0.04 * w) & (across < 0.2 * w)
        middle = beside.sum(1) >= 2         # a stripe with neighbors on both sides
        found[ids] = middle | (beside & middle).any(1)
        return found

    # ---------- search ----------
    def _score_maps(self, dash, limits, w):
        """How good is it to pass through each place, for 18 directions."""
        pad = int(0.3 * w)
        rows, cols = limits.shape
        wide = cv2.copyMakeBorder(limits, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        shift = lambda dx, dy: wide[pad + dy:pad + dy + rows, pad + dx:pad + dx + cols]
        base = -1.5 * limits
        if self.previous is not None:
            canvas = np.full((rows, cols), 255, np.uint8)
            cv2.polylines(canvas, [np.rint(self.previous / 2).astype(np.int32)], False, 0, 1)
            distance = cv2.distanceTransform(canvas, cv2.DIST_L2, 3)
            base = base - 0.4 * np.minimum(distance * (2 / w), 0.5)
        edge_value = 0.45 if self.calibrated else 0.0   # width still unknown: dashes only
        side_costs = ((0.32, -0.35), (0.2, -0.7)) if self.calibrated else ()
        # The edge may be a little off (hand-drawn road), so accept it softly
        soft = np.minimum(cv2.GaussianBlur(wide, (0, 0), 0.03 * w) * 1.6, 1)
        shift_soft = lambda dx, dy: soft[pad + dy:pad + dy + rows, pad + dx:pad + dx + cols]
        scores = np.zeros((18, rows + 2, cols + 2), np.float32)     # zero frame = outside
        for i in range(18):
            angle = np.radians(i * 10)
            dx, dy = np.sin(angle), -np.cos(angle)
            c2, s2 = dx * dx - dy * dy, 2 * dx * dy
            out = np.maximum(1.0 * (dash[..., 0] + c2 * dash[..., 1] + s2 * dash[..., 2]), 0)
            np.minimum(out, 2.0, out)
            out += base
            ox, oy = int(round(-dy * 0.25 * w)), int(round(dx * 0.25 * w))
            out += edge_value * (shift_soft(ox, oy) + shift_soft(-ox, -oy))
            for part, weight in side_costs:
                ox, oy = int(round(-dy * part * w / 2)), int(round(dx * part * w / 2))
                out += weight * (shift(ox, oy) + shift(-ox, -oy))
            scores[i, 1:-1, 1:-1] = out * self.nearness
        return scores

    def _search(self, maps, w):
        """Grow many lines step by step and keep only the best ones (beam search)."""
        scores = self._score_maps(*maps, w)
        rows, cols = scores.shape[1:]
        flat = scores.ravel()
        step = 0.1 * w
        e, a = np.meshgrid(np.linspace(-0.55, 0.55, 15) * w, np.radians(np.arange(-90, 91, 10)))
        e, a = e.ravel().astype(np.float32), a.ravel().astype(np.float32)
        x, y = CAR_X + e * np.cos(a), CAR_Y + e * np.sin(a)
        # Fair start: a line that begins ahead of the car would collect marks
        # earlier and push out the right one, so slide every start level with the car.
        slide = np.clip((CAR_Y - y) / np.maximum(np.cos(a), 0.3), -0.6 * w, 0.6 * w)
        x, y = x - slide * np.sin(a), y + slide * np.cos(a)
        bend = np.zeros_like(x)
        score = -0.3 * np.abs(e) / w - 0.15 * np.abs(a)
        history = [(x, y, a, None)]
        options = len(self.BENDS)
        for number in range(self.STEPS):
            parent = np.repeat(np.arange(len(x)), options)
            nb = np.tile(self.BENDS, len(x))
            turn = nb * 0.1
            na = a[parent] + turn
            mid = na - turn / 2
            nx, ny = x[parent] + step * np.sin(mid), y[parent] - step * np.cos(mid)
            ix = np.clip(nx * 0.5 + 1.5, 0, cols - 1).astype(np.int32)
            iy = np.clip(ny * 0.5 + 1.5, 0, rows - 1).astype(np.int32)
            direction = np.rint(na * (18 / np.pi)).astype(np.int32)
            s = score[parent] + flat[((direction % 18) * rows + iy) * cols + ix]
            s -= self.BEND_COST * np.abs(nb) + self.WOBBLE_COST * np.abs(nb - bend[parent])
            # keep one line of each group of near-identical ones, then the best BEAM
            order = np.argsort(s)
            key = ((iy[order] // 2) * cols + ix[order] // 2) * 36 + direction[order] % 36
            self.table[key] = order
            beam = self.beam[0] if number < 9 else self.beam[1]   # the first steps are blind
            order = order[self.table[key] == order][:-beam - 1:-1]
            x, y, a, bend, score = nx[order], ny[order], na[order], nb[order], s[order]
            history.append((x, y, a, parent[order]))
        i, path = 0, []
        for x, y, a, parent in reversed(history):
            path.append((x[i], y[i], a[i]))
            i = parent[i] if parent is not None else 0
        return float(score[0]), np.array(path[::-1], np.float32)

    # ---------- one frame ----------
    @staticmethod
    def _look(image, x, y):
        xi, yi = np.rint(x / 2).astype(np.int32), np.rint(y / 2).astype(np.int32)
        rows, cols = image.shape
        ok = (xi >= 0) & (xi < cols) & (yi >= 0) & (yi < rows)
        return image[np.clip(yi, 0, rows - 1), np.clip(xi, 0, cols - 1)] * ok

    def _find_edges(self, limits, path, w, nearest=0.30, farthest=0.76):
        """From each center point look sideways; the first road limit is the edge.
        Returns the distance to the edge on each side, nan where not seen."""
        x, y, a = path.T
        reach = np.arange(nearest, farthest, 0.03) * w
        result = []
        for sign in (-1, 1):
            v = self._look(limits, x[:, None] + sign * reach * np.cos(a)[:, None],
                           y[:, None] + sign * reach * np.sin(a)[:, None])
            hit = v > 0.25        # low, because a thin line is weak in the half-size map
            first = hit.argmax(1)
            # move from the rim of the mark to its middle, at most 2 samples
            for _ in range(2):
                after = np.minimum(first + 1, len(reach) - 1)
                row = np.arange(len(x))
                first = np.where(v[row, after] > v[row, first] + 0.02, after, first)
            result.append(np.where(hit.any(1), reach[first], np.nan))
        return result

    def _dash_agreement(self, dash, path, left, right, used, w):
        """1 when the dashes on this road lie on the line, 0 when they lie beside it."""
        x, y, a = path[used].T
        if len(x) == 0:
            return 1.0
        offsets = np.arange(-0.42, 0.43, 0.04) * w
        px = x[:, None] + offsets * np.cos(a)[:, None]
        py = y[:, None] + offsets * np.sin(a)[:, None]
        c2, s2 = -np.cos(2 * a)[:, None], -np.sin(2 * a)[:, None]
        v = 0.5 * (self._look(dash[..., 0], px, py) + c2 * self._look(dash[..., 1], px, py)
                   + s2 * self._look(dash[..., 2], px, py))
        # only between the edges: a neighboring road has dashes of its own
        inside = (offsets > -np.nan_to_num(left[used], nan=w)[:, None] + 0.06 * w) & \
                 (offsets < np.nan_to_num(right[used], nan=w)[:, None] - 0.06 * w)
        v = np.where(inside & (v > 0.55), v, 0)
        on = np.abs(offsets) < 0.11 * w
        good, bad = float((v[:, on].max(1) > 0).sum()), float((v[:, ~on].max(1) > 0).sum())
        return 1.0 if bad < 2 else (good + 1) / (good + bad + 1)

    def detect(self, image):
        horizon = self.horizon.update(image)
        top, visible = self.view.warp(image, horizon)
        marks, road_share = self._find_marks(top, visible)
        w = ROAD
        dash, limits = maps = self._sort_marks(marks, w, visible)
        _, path = self._search(maps, w)
        x, y, a = path.T
        left, right = self._find_edges(limits, path, w) if self.calibrated \
            else self._find_edges(limits, path, w, 0.18, 1.1)
        both = left + right

        if self.calibrated:
            # Road that seems to widen with distance means the horizon is wrong
            ok = np.flatnonzero(~np.isnan(both))
            if len(ok) >= 6 and np.ptp(y[ok]) > 0.6 * w:
                slope = np.polyfit((CAR_Y - y[ok]) / self.view.scale, both[ok] / w, 1)[0]
                self.horizon.correct(slope * self.view.f)

        xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
        inside = (xi >= 0) & (xi < VIEW_W) & (yi >= 0) & (yi < VIEW_H)
        inside[inside] = visible[yi[inside], xi[inside]]
        c2, s2 = -np.cos(2 * a), -np.sin(2 * a)
        dashes = 0.5 * (self._look(dash[..., 0], x, y) + c2 * self._look(dash[..., 1], x, y)
                        + s2 * self._look(dash[..., 2], x, y))
        # A dash also supports the gap next to it
        has_dash = np.convolve(np.pad(dashes, 1, "edge"), np.ones(3), "valid") > 0.6
        has_left, has_right = ~np.isnan(left), ~np.isnan(right)
        used = (np.arange(len(x)) < 18) & (inside | has_left | has_right)
        count = max(int(used.sum()), 1)
        support = np.where(has_dash, 0.9, 0.0)
        support = np.maximum(support, np.where(has_left & has_right, 0.9, (has_left | has_right) * 0.6))
        support = np.where(has_dash & (has_left | has_right), 1.0, support)
        blocked = self._look(limits, x, y)
        confidence = support[used].sum() / max(count, 8) - 1.5 * blocked[used].sum() / count
        confidence *= min(road_share / 0.5, 1) * self._dash_agreement(dash, path, left, right, used, w)
        confidence = float(np.clip(confidence, 0, 1))

        shares = tuple(float(v[used].sum() / count) for v in (has_dash, has_left, has_right))
        if shares[0] >= 0.35:
            source = "dashes"
        elif np.sum((has_left & has_right)[used]) >= 0.35 * count:
            source = "two edges"
        else:
            source = "one edge"

        # Draw only what was seen: straight below the first mark, nothing after the last
        seen = np.flatnonzero(support > 0)
        first, end = (seen[0], min(seen[-1] + 2, len(path))) if len(seen) else (0, 2)
        back = np.arange(first, 0, -1)[:, None] * 0.1 * w
        path[:first, :2] = path[first, :2] - back * [np.sin(a[first]), -np.cos(a[first])]
        # The search is loose around the nearest dash: move the line to the middle of
        # the dashes, and below the nearest one just continue straight.
        side = np.stack([np.cos(a), np.sin(a)], -1)
        offsets = np.arange(-0.16, 0.17, 0.02) * w
        near = self._look(dash[..., 0], x[:, None] + offsets * side[:, :1],
                          y[:, None] + offsets * side[:, 1:])
        on_dash = np.flatnonzero(near[:end].max(1) > 0.5)
        known_from = int(first)
        if len(on_dash):
            move = (near[on_dash] @ offsets) / near[on_dash].sum(1)
            path[:, :2] += side * np.interp(np.arange(len(path)), on_dash, move)[:, None]
            k = on_dash[0]
            if first < k <= 6:
                ahead = path[k + 2, :2] - path[k, :2]
                back = np.arange(k, 0, -1)[:, None] * 0.1 * w
                path[:k, :2] = path[k, :2] - back * ahead / np.linalg.norm(ahead)
                known_from = int(k)
        center = path[:end, :2]
        lane = Lane(confidence, source, center, (path[:, :2] - side * left[:, None])[:end],
                    (path[:, :2] + side * right[:, None])[:end], known_from, shares, horizon, self.calibrated)
        if confidence >= self.cfg["detector"]["min_confidence"]:
            self.previous, self.lost = center, 0
        else:
            self.lost += 1
            if self.lost > 12:
                self.previous = None
            lane.source = "none" if self.previous is None else "memory"
            if self.previous is not None:
                lane.center = self.previous

        if not self.calibrated:     # measure the road from the dashes to both edges
            self.frames_seen += 1
            ok = has_dash & (np.arange(len(x)) < 16)
            self.width_checks[0].extend(left[ok & has_left])
            self.width_checks[1].extend(right[ok & has_right])
            enough = min(len(v) for v in self.width_checks) >= 20
            if enough and self.frames_seen >= self.cfg["track"]["calibration_frames"]:
                measured = sum(float(np.median(v)) for v in self.width_checks)
                self.calibrated, self.previous = True, None
                self.view.scale *= ROAD / measured
                self.view.maps.clear()
        lane.debug = {"top": top, "visible": visible, "marks": marks, "road_share": road_share}
        return lane
