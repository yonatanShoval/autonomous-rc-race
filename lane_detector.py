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
        self.offset = float(np.clip(self.offset - 0.1 * np.clip(error, -12, 12), -25, 60))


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
        self.no_dashes = 0          # frames since dashes were seen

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
        # Ground that the camera cannot see is black here. Without this, a narrow piece of
        # road beside it would look like a light mark.
        value = np.where(visible, value, np.uint8(level))
        thin = cv2.morphologyEx(value, cv2.MORPH_TOPHAT if polarity > 0 else cv2.MORPH_BLACKHAT, kernel)
        if self.road_level is None:
            self.road_level = level
        # The nearest ground is normally road, but in a turn it may be beside the road. So
        # learn from it only at the start and when the road was lost; see _road_share.
        if not self.calibrated or (self.lost > 12 and abs(level - self.road_level) < 45) or self.lost > 50:
            self.road_level += 0.2 * (level - self.road_level)
        strength = float(np.percentile(thin[::3, ::3][visible[::3, ::3]], 98))
        self.contrast = strength if self.contrast is None else self.contrast + 0.1 * (strength - self.contrast)
        limit = max(18.0, 0.45 * self.contrast)
        far = (value.astype(np.float32) - self.road_level) * polarity
        marks = ((thin > limit) | (far > max(limit, 40))) & visible
        road_share = float(np.mean(np.abs(near - self.road_level) < limit))
        self.value, self.limit = value, limit
        return marks.astype(np.uint8), road_share

    def _road_share(self, path, visible, w):
        """Look at the ground on both sides of the line, between the dashes and the edges.
        Returns the share that looks like road and its brightness, or None if we see too
        little of it."""
        x, y, a = path.T
        offsets = np.array([-0.3, -0.22, -0.15, 0.15, 0.22, 0.3]) * w
        points = np.stack([x[:, None] + offsets * np.cos(a)[:, None],
                           y[:, None] + offsets * np.sin(a)[:, None]], -1).reshape(-1, 2)
        points = np.rint(points[self._visible_points(points, visible)]).astype(int)
        if len(points) < 20:
            return None
        values = self.value[points[:, 1], points[:, 0]].astype(np.float32)
        return float(np.mean(np.abs(values - self.road_level) < self.limit)), float(np.median(values))

    def _sort_marks(self, marks, w):
        """Split marks into dashes (with their direction) and road limits.
        The result is half size, which is enough for the search."""
        n, labels, stats, _ = cv2.connectedComponentsWithStats(marks)
        area = stats[:, cv2.CC_STAT_AREA]
        size = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        small = (area >= 12) & (size < 0.42 * w) & (area < 0.045 * w * w)
        small[0] = False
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
            base = base - self.memory_cost[::2, ::2] * np.minimum(distance * (2 / w), 0.5)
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
            beam = self.BEAM_START if number < 9 else self.BEAM   # the first steps are blind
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

    def _jumped(self, center):
        """True when the new line is not the road we are on: its beginning (half a road
        width) must lie on the remembered line and have the same direction. Further
        ahead the new line may differ, because now we see it better."""
        old, start = self.previous, center[:5]
        if len(old) < 3 or len(start) < 2:
            return False
        # Only the part ahead: the road behind us may pass near another road.
        # The memory ends where the view ended, so continue it straight.
        here = int(np.hypot(old[:, 0] - CAR_X, old[:, 1] - CAR_Y).argmin())
        end = old[-1] - old[-3]
        longer = old[-1] + np.arange(1, 9)[:, None] * 0.1 * ROAD * end / max(np.hypot(*end), 1e-6)
        ahead = np.vstack([old[max(here - 1, 0):], longer])
        apart = np.hypot(*(start[:, None] - ahead[None]).transpose(2, 0, 1))
        same_way = (np.gradient(start, axis=0) * np.gradient(ahead, axis=0)[apart.argmin(1)]).sum() > 0
        return not same_way or np.median(apart.min(1)) > self.cfg["detector"]["max_jump"] * ROAD

    @staticmethod
    def _visible_points(points, visible):
        """Which points are on ground that the camera sees now."""
        xi, yi = np.rint(points).astype(int).T
        ok = (xi >= 0) & (xi < VIEW_W) & (yi >= 0) & (yi < VIEW_H)
        ok[ok] = visible[yi[ok], xi[ok]]
        return ok

    def _cut_at_edge(self, line, limits):
        """A road does not continue beyond its own edge."""
        here = int(np.hypot(line[:, 0] - CAR_X, line[:, 1] - CAR_Y).argmin())
        hit = np.flatnonzero(self._look(limits, *line.T) > 0.6)
        hit = hit[hit > here + 5]
        return line[:hit[0]] if len(hit) else line

    def _join_memory(self, center, inside, on_dash, both_edges, visible):
        """Use the new line where we see its marks, and the remembered line elsewhere.
        In a tight turn the road leaves the picture, but we saw it before."""
        old = self.previous
        seen = np.flatnonzero(inside)
        dashes = np.intersect1d(seen, on_dash)
        seen = dashes if len(dashes) >= 2 and dashes[-1] > dashes[0] + 1 else seen
        first, last = seen[0], seen[-1]
        if last < first + 2:
            return old
        far = lambda point: np.hypot(*(old - point).T)
        # Beyond the last dash the new line is a guess, unless both edges are seen there
        sure = both_edges[last + 1:len(center)]
        sure = len(sure) if sure.all() else int(sure.argmin())
        before, after = center[:first], center[last + 1:last + 1 + max(sure, 2)]
        d = far(center[first])
        i = int(d.argmin())
        if d[i] < 0.3 * ROAD and i > 0:
            before = old[max(0, i - 12):i]
        d = far(center[last])
        d[:i] = np.inf
        j = int(d.argmin())
        if d[j] < 0.3 * ROAD and len(old) - j > 3:
            hidden = np.flatnonzero(~self._visible_points(old[j + 1:], visible))
            if len(hidden) and hidden[0] <= 8:     # the road leaves the picture here
                after = old[j + 1:j + 30]
        # A road never folds back: starting from the part that we see, skip remembered
        # points that turn more than 75 degrees at once
        def grow(kept, points):
            for point in points:
                step, before_it = point - kept[-1], kept[-1] - kept[-2]
                length = np.hypot(*step)
                if length > 0.05 * ROAD and step @ before_it > 0.25 * length * np.hypot(*before_it):
                    kept.append(point)
            return kept
        line = grow(list(center[first:last + 1]), after)
        return np.array(grow(line[::-1], before[::-1])[::-1], np.float32)

    def _track(self, dash, visible):
        """Check the remembered line against the dashes that we see now, and move it onto
        them. Returns the line and the share of its visible part that lies on dashes
        (0 = not confirmed)."""
        line = self.previous
        if len(line) < 4:
            return line, 0.0
        forward = np.gradient(line, axis=0)
        forward /= np.maximum(np.hypot(*forward.T), 1e-6)[:, None]
        side = np.stack([-forward[:, 1], forward[:, 0]], 1)
        offsets = np.arange(-0.2, 0.21, 0.02) * ROAD
        px = line[:, :1] + offsets * side[:, :1]
        py = line[:, 1:] + offsets * side[:, 1:]
        c2 = (forward[:, :1] ** 2 - forward[:, 1:] ** 2)
        s2 = 2 * forward[:, :1] * forward[:, 1:]
        v = 0.5 * (self._look(dash[..., 0], px, py) + c2 * self._look(dash[..., 1], px, py)
                   + s2 * self._look(dash[..., 2], px, py))
        on_dash = np.flatnonzero(v.max(1) > 0.5)
        seen = int(self._visible_points(line, visible).sum())
        if len(on_dash) < 3 or len(on_dash) < 0.3 * seen:
            return line, 0.0
        v = np.maximum(v[on_dash], 0)
        move = np.interp(np.arange(len(line)), on_dash, (v @ offsets) / v.sum(1))
        return (line + side * move[:, None]).astype(np.float32), min(len(on_dash) / seen, 1.0)

    def _memory_ahead(self):
        """How much of the remembered line is still ahead of the car, in road widths."""
        old = self.previous
        i = int(np.hypot(old[:, 0] - CAR_X, old[:, 1] - CAR_Y).argmin())
        return float(np.hypot(*np.diff(old[i:], axis=0).T).sum()) / ROAD

    def detect(self, image, expected=None):
        """`expected` = where the last line should be now, if the car's motion is known."""
        horizon = self.horizon.update(image)
        top, visible = self.view.warp(image, horizon)
        self.memory_cost = np.full(visible.shape, 0.4, np.float32)
        if expected is not None:        # known motion: trust the memory where we cannot see
            self.previous = expected
            self.memory_cost[~visible] = self.cfg["detector"]["known_motion_cost"]
        marks, road_share = self._find_marks(top, visible)
        w = ROAD
        dash, limits = maps = self._sort_marks(marks, w)
        if expected is not None:
            expected = self.previous = self._cut_at_edge(expected, limits)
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
        beside = self._road_share(path[:18], visible, w) if self.calibrated else None
        if beside is not None:
            road_share = beside[0]
        agreement = self._dash_agreement(dash, path, left, right, used, w)
        parts = (support[used].sum() / max(count, 8), blocked[used].sum() / count, road_share, agreement)
        confidence *= min(road_share / 0.5, 1) * agreement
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
        crossing = np.flatnonzero((blocked > 0.6) & (np.arange(len(path)) > first + 5))
        if len(crossing):               # the road does not continue beyond its own edge
            end = min(end, crossing[0])
        back = np.arange(first, 0, -1)[:, None] * 0.1 * w
        path[:first, :2] = path[first, :2] - back * [np.sin(a[first]), -np.cos(a[first])]
        # The search is loose around the nearest dash: move the line to the middle of
        # the dashes, and below the nearest one just continue straight.
        side = np.stack([np.cos(a), np.sin(a)], -1)
        offsets = np.arange(-0.16, 0.17, 0.02) * w
        near = self._look(dash[..., 0], x[:, None] + offsets * side[:, :1],
                          y[:, None] + offsets * side[:, 1:])
        on_dash = np.flatnonzero(near[:end].max(1) > 0.5)
        if len(on_dash):
            move = (near[on_dash] @ offsets) / near[on_dash].sum(1)
            path[:, :2] += side * np.interp(np.arange(len(path)), on_dash, move)[:, None]
            k = on_dash[0]
            if first < k <= 6:
                ahead = path[k + 2, :2] - path[k, :2]
                back = np.arange(k, 0, -1)[:, None] * 0.1 * w
                path[:k, :2] = path[k, :2] - back * ahead / np.linalg.norm(ahead)
        center = path[:end, :2]
        if expected is not None and inside[:end].any():
            if self._jumped(center[inside[:end]]):   # probably another road
                confidence *= 0.4
            elif source != "dashes" and (self._memory_ahead() > 0.4 or self.no_dashes < 25):
                confidence *= 0.4       # a guess from the edges is worse than what we saw before
            else:
                center = self._join_memory(center, inside[:end], on_dash, has_left & has_right, visible)
        lane = Lane(confidence, source, center, (path[:, :2] - side * left[:, None])[:end],
                    (path[:, :2] + side * right[:, None])[:end], shares, horizon, self.calibrated)
        if beside is not None and confidence >= self.cfg["detector"]["min_confidence"]:
            self.road_level += 0.2 * (beside[1] - self.road_level)      # follow the light
        if expected is not None and confidence < self.cfg["detector"]["min_confidence"]:
            tracked, support = self._track(dash, visible)
            if support > 0:             # the remembered line still lies on dashes
                confidence = 0.5 + 0.4 * support
                lane = Lane(confidence, "dashes", tracked, horizon=horizon, calibrated=True)
                center, source = tracked, "dashes"
        self.no_dashes += 1
        if confidence >= self.cfg["detector"]["min_confidence"]:
            self.previous, self.lost = center, 0
            if source == "dashes":
                self.no_dashes = 0
        else:
            self.lost += 1
            # When the motion is known the memory stays right for longer
            if self.lost > (12 if expected is None else self.cfg["detector"]["known_motion_frames"]):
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
        lane.debug = {"top": top, "marks": marks, "road_share": road_share, "parts": parts, "found": path[:end, :2]}
        return lane
