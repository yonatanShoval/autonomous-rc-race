"""Plans the target path: a path that the car can really drive and that stays on the road.

The center line has corners sharper than the car's turning circle. So we imagine
many short drives (rollouts): several steering values, one after the other. We keep
the drive that stays closest to the road center without coming near the edges.
In a tight corner this gives a path that enters from the outer side by itself.

All lengths are in cm. Points are (x to the right, y ahead).
"""
import numpy as np

STEERING = np.array([-1, -0.6, -0.3, -0.1, 0, 0.1, 0.3, 0.6, 1])    # share of the steering limit
SEGMENTS, STEPS, STEP_CM = 6, 4, 1.5        # 6 parts of 6 cm, checked every 1.5 cm
KEEP = 150                                  # best drives kept after each part


def resample(points, step=1.0):
    """Evenly spaced points along a line."""
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    s = np.arange(0, way[-1] + 1e-6, step)
    return np.stack([np.interp(s, way, points[:, 0]), np.interp(s, way, points[:, 1])], 1)


def smooth(points, sigma):
    """Gaussian smoothing that keeps both ends in place."""
    r = int(3 * sigma) + 1
    if len(points) <= r:
        return points
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    # continue the line beyond its ends by mirroring it through the end point
    padded = np.vstack([2 * points[0] - points[r:0:-1], points, 2 * points[-1] - points[-2:-r - 2:-1]])
    return np.stack([np.convolve(padded[:, k], kernel, "valid") for k in (0, 1)], 1)


class _Place:
    """Follows the nearest center-line point of many imagined cars. It may only move
    forward along the line, so a neighboring road is never mistaken for ours."""

    def __init__(self, line, x, y, first_window):
        self.line = line
        self.index = np.zeros(1, int)
        self.move(x, y, first_window)

    def move(self, x, y, window=7):
        near = np.minimum(self.index[:, None] + np.arange(window), len(self.line) - 1)
        d = np.hypot(self.line[near, 0] - x[:, None], self.line[near, 1] - y[:, None])
        best = d.argmin(1)
        rows = np.arange(len(x))
        self.index = near[rows, best]
        # after the known end of the line nothing is known, so nothing is counted
        return np.where(self.index >= len(self.line) - 1, 0.0, d[rows, best])


def plan(line, limit_left, limit_right, steer, allowed, front_cm):
    """`line`: center line every 1 cm, starting beside the car. The car (rear axle) is at
    (0, 0) and looks ahead. `limit_*`: sharpest curvature to each side. `steer`: steering
    now, -1 to 1. `allowed`: how far from the center the axles may go. `front_cm`: from
    the rear to the front axle.
    Returns the path every 1.5 cm, its steering (-1 to 1), and how far it leaves the allowed area."""
    x = y = heading = np.zeros(1)
    rear, front = _Place(line, x, y, 6), _Place(line, x, y + front_cm, 14)
    cost, over, last = np.zeros(1), np.zeros(1), np.full(1, steer)
    heading_of_line = np.unwrap(np.arctan2(*np.gradient(line, axis=0).T))
    history = []
    for _ in range(SEGMENTS):
        parent = np.repeat(np.arange(len(x)), len(STEERING))
        s = np.tile(STEERING, len(x))
        x, y, heading, cost, over = x[parent], y[parent], heading[parent], cost[parent], over[parent]
        rear.index, front.index = rear.index[parent], front.index[parent]
        cost = cost + 0.3 * np.abs(s - last[parent]) + 0.05 * s * s
        turn = s * np.where(s > 0, limit_right, limit_left) * STEP_CM
        points = []
        for _ in range(STEPS):
            middle = heading + turn / 2
            x, y, heading = x + STEP_CM * np.sin(middle), y + STEP_CM * np.cos(middle), heading + turn
            for place, px, py in ((rear, x, y),
                                  (front, x + front_cm * np.sin(heading), y + front_cm * np.cos(heading))):
                d = place.move(px, py)
                out = np.maximum(d - allowed, 0)
                cost = cost + 0.12 * (d / allowed) ** 2 + 4 * out ** 2 + 1.0 * (out > 0)
                over = np.maximum(over, out)
            points.append((x, y))
        # at the end the car should look along the road and have made progress
        final = cost + 1.5 * (heading - heading_of_line[rear.index]) ** 2 - 0.05 * rear.index
        order = np.argsort(final)[:KEEP]
        history.append((np.stack([np.stack(p, 1) for p in points], 1)[order], s[order], parent[order]))
        x, y, heading, cost, over, last = (v[order] for v in (x, y, heading, cost, over, s))
        rear.index, front.index = rear.index[order], front.index[order]
    i, parts, steering = 0, [], []
    for points, s, parent in reversed(history):
        parts.append(points[i])
        steering.append(s[i])
        i = parent[i]
    path = np.vstack([[0.0, 0.0]] + parts[::-1])
    return path, np.array(steering[::-1]), float(over[0])
