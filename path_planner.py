"""Plans a line through the whole visible road that this car can really drive.

1. Remember the road: keep the last center line, move it as the car moves, and join
   it to the new one. The picture never shows the road next to the car, and in a sharp
   corner the end of the road leaves the picture.
2. Try about 200 simple drives: turn the wheel to A now, and to B after a few cm.
   A and B are never sharper than the car can turn. "When to start turning" is the
   distance at which B begins.
3. Choose the drive whose four wheels stay farthest from the road edges. In a sharp
   corner this drives itself from the outer side to the inner side.

Points are (cm to the right, cm ahead) of the rear axle; angle 0 = ahead, right is positive.
"""
import cv2
import numpy as np

STEP = 2.0              # cm between two checked places of a drive
CELL = 0.2              # cm, for the map of distances from the center line
MAP_RIGHT, MAP_AHEAD, MAP_BACK = 40, 45, 20     # size of this map to each side, in cm


def move(points, place):
    """The same points, seen from a car that has moved to `place` (right, ahead, angle)."""
    right, ahead, angle = place
    d = points - (right, ahead)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], 1)


def distance_map(line):
    """Returns a function: how far is the place (x, y) from this line, in cm?"""
    size = (int(2 * MAP_RIGHT / CELL), int((MAP_AHEAD + MAP_BACK) / CELL))
    canvas = np.full(size[::-1], 255, np.uint8)
    pixels = np.rint((line + (MAP_RIGHT, MAP_BACK)) / CELL).astype(np.int32)
    cv2.polylines(canvas, [pixels], False, 0, 1)
    far = cv2.distanceTransform(canvas, cv2.DIST_L2, 5) * CELL

    def distance(px, py):
        column = np.clip((px + MAP_RIGHT) / CELL, 0, size[0] - 1).astype(np.int32)
        row = np.clip((py + MAP_BACK) / CELL, 0, size[1] - 1).astype(np.int32)
        return far[row, column]
    return distance


class RoadMemory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.line = self.seen = None    # points, and the time when each was last seen
        self.joined = False             # the last picture continued the remembered road next to the car

    def update(self, new, moved, time, known_from=0):
        """new: center line in this picture, or None. moved: how far the car went since the
        last picture. known_from: the points of `new` before this one are only a guess. Returns the line from behind the car to the last known point."""
        old = seen = None
        self.joined = new is None
        if self.line is not None:
            keep = time - self.seen < self.cfg["remember_s"]
            old, seen = move(self.line, moved)[keep], self.seen[keep]
            keep = old[:, 1] > -self.cfg.get("remember_back_cm", 8)
            old, seen = old[keep], seen[keep]
            if len(old) < 2:
                old = None
        if new is not None:
            now = np.full(len(new), float(time))
            if old is not None:
                # Next to the car nothing is really seen, so prefer the memory there
                visible = np.flatnonzero(new[:, 1] > self.cfg["blind_cm"])
                first = min(max(visible[0] if len(visible) else 0, known_from), len(new) - 2)
                for start in (True, False):
                    end = first if start else len(new) - 1
                    distance = np.hypot(*(old - new[end]).T)
                    i = int(distance.argmin())
                    if distance[i] > 1.5:       # the memory does not fit the picture
                        continue
                    if start and i > 0:
                        self.joined = True
                        before, before_seen = old[:i], seen[:i]
                        # close the small gap between them gradually
                        way = np.hypot(*(before - old[i]).T)
                        before = before + (new[end] - old[i]) * np.clip(1 - way / 8, 0, 1)[:, None]
                        new, now = np.r_[before, new[first:]], np.r_[before_seen, now[first:]]
                    elif not start:
                        after = old[i + 1:] + (new[-1] - old[i])
                        new, now = np.r_[new, after], np.r_[now, seen[i + 1:]]
            old, seen = new, now
        self.line, self.seen = old, seen
        return old


class PathPlanner:
    def __init__(self, cfg, half_road):
        """half_road: from the center line to the edge line, in cm."""
        self.cfg, self.half_road = cfg, half_road
        self.steps = np.arange(STEP / 2, cfg["plan_ahead_cm"], STEP)
        self.switch = np.array(cfg["plan_switch_cm"], float)

    def plan(self, line, place, wheel_now, curvature):
        """Returns (Wheel % for now, the chosen drive as points), or None if too little road
        is known. place: where the car will be when the command starts to work.
        curvature: function from Wheel % to 1 / radius."""
        cfg = self.cfg
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        even = np.arange(0, way[-1], 1.0)           # one point per cm is enough here
        line = np.stack([np.interp(even, way, line[:, 0]), np.interp(even, way, line[:, 1])], 1)
        nearest = int(np.hypot(*(line - place[:2]).T).argmin())
        count = int(min((even[-1] - even[nearest]) / STEP - 2, len(self.steps)))
        if count < 4:
            return None

        # All the drives: every A, every distance, every B
        near_now = np.clip(wheel_now + np.array([-8, -3, 0, 3, 8]), 0, 100)
        a, d, b = np.meshgrid(np.r_[np.linspace(0, 100, 7), near_now], self.switch,
                              np.linspace(0, 100, 5), indexing="ij")
        a, d, b = a.ravel(), d.ravel(), b.ravel()
        bend = np.where(self.steps[:count, None] < d, curvature(a), curvature(b))
        turn = np.cumsum(bend * STEP, 0)
        angle = place[2] + turn
        middle = angle - bend * STEP / 2
        x = place[0] + np.cumsum(np.sin(middle), 0) * STEP
        y = place[1] + np.cumsum(np.cos(middle), 0) * STEP

        # How far from the center line is every wheel?
        distance = distance_map(line)
        c, s = np.cos(angle), np.sin(angle)
        half, front = cfg["car_width_cm"] / 2, cfg["wheelbase_cm"]
        wheels = np.maximum.reduce([distance(x + f * s + r * c, y + f * c - r * s)
                                    for f in (0, front) for r in (-half, half)])
        body = distance(x + front / 2 * s, y + front / 2 * c)

        # At its end the drive must point along the road
        end = np.hypot(line[:, 0] - x[-1][:, None], line[:, 1] - y[-1][:, None]).argmin(1)
        ahead, behind = np.minimum(end + 1, len(line) - 1), np.maximum(end - 1, 0)
        road = line[ahead] - line[behind]
        miss = (angle[-1] - np.arctan2(road[:, 0], road[:, 1]) + np.pi) % (2 * np.pi) - np.pi

        cost = ((wheels / self.half_road) ** 8).mean(0) \
            + cfg["plan_center_weight"] * ((body / self.half_road) ** 2).mean(0) \
            + cfg["plan_end_weight"] * miss ** 2 \
            + cfg["plan_calm_weight"] * ((a - wheel_now) / 100) ** 2
        best = int(cost.argmin())
        return float(a[best]), np.stack([x[:, best], y[:, best]], 1)
