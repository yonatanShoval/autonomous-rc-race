"""How the car really moves, measured from the ground in its own video.

Small spots on the ground are followed in the bird's-eye view. The shift and the turn that
explain how they moved are the movement of the car. The commands are not used, so the
battery, the motor and the steering do not matter.

A place is (cm to the right, cm ahead, angle) in a fixed map that begins at the first
picture; angle 0 = ahead, right is positive.
"""
from collections import deque

import cv2
import numpy as np

from lane_detector import CAR_X, CAR_Y, ROAD

MIN_SPOTS = 8               # spots that must agree about the movement
KEEP_PICTURES = 8           # after this many pictures choose new spots ...
KEEP_CM = 1.5               # ... or after this much movement


def add(place, step):
    """The place after moving by `step`, which is seen from `place`."""
    x, y, a = place
    right, ahead, angle = step
    return np.array([x + right * np.cos(a) + ahead * np.sin(a),
                     y - right * np.sin(a) + ahead * np.cos(a), a + angle])


def to_map(points, place):
    """Points (right, ahead) seen from `place` -> points in the map."""
    x, y, a = place
    p = np.asarray(points, float)
    return np.stack([x + p[..., 0] * np.cos(a) + p[..., 1] * np.sin(a),
                     y - p[..., 0] * np.sin(a) + p[..., 1] * np.cos(a)], -1)


class Odometer:
    def __init__(self, config):
        self.cm = config["track"]["road_width_cm"] / ROAD
        self.axle = np.array([CAR_X, CAR_Y + config["controller"]["camera_to_rear_axle_cm"] / self.cm])
        self.place = np.zeros(3)
        self.way = 0.0              # cm driven; driving back counts as minus
        self.last_step = np.zeros(3)
        self.measured = False       # False: the ground was not clear, the last movement was repeated
        self.start = None           # place and way at the picture where the spots were chosen

    def _choose_spots(self, picture, visible):
        mask = visible.astype(np.uint8) * 255
        mask[:70] = 0               # far ground is not sharp enough
        self.spots = cv2.goodFeaturesToTrack(picture, 80, 0.02, 6, mask=mask)
        self.now, self.count = self.spots, 0
        self.start = None if self.spots is None or len(self.spots) < MIN_SPOTS else (self.place, self.way)

    def update(self, top, visible):
        """top: the bird's-eye picture. Returns the new place."""
        picture = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        self.measured, before = False, self.place
        if self.start is not None:
            self.now, ok, _ = cv2.calcOpticalFlowPyrLK(self.previous, picture, self.now, None,
                                                       winSize=(21, 21), maxLevel=3)
            ok = ok[:, 0] > 0
            self.spots, self.now = self.spots[ok], self.now[ok]
            self.count += 1
            step = self._fit() if len(self.now) >= MIN_SPOTS else None
            if step is not None:
                self.measured, self.place = True, add(self.start[0], step)
                moved = self.place - before
                ahead = moved[0] * np.sin(before[2]) + moved[1] * np.cos(before[2])
                right = moved[0] * np.cos(before[2]) - moved[1] * np.sin(before[2])
                self.last_step = np.array([right, ahead, moved[2]])
        if not self.measured and self.start is not None:
            self.place = add(before, self.last_step)
        self.way += self.last_step[1] if self.start is not None else 0.0
        if self.start is None or not self.measured or self.count >= KEEP_PICTURES \
                or np.hypot(*(self.place - self.start[0])[:2]) > KEEP_CM:
            self._choose_spots(picture, visible)
        self.previous = picture
        return self.place

    def _fit(self):
        """The movement since the spots were chosen, or None."""
        matrix, same = cv2.estimateAffinePartial2D(self.spots - self.axle, self.now - self.axle,
                                                   ransacReprojThreshold=1.5)
        if matrix is None or same.sum() < MIN_SPOTS or abs(np.hypot(*matrix[0, :2]) - 1) > 0.06:
            return None
        # The ground turns left when the car turns right
        turn = -np.arctan2(matrix[1, 0], matrix[0, 0])
        x, y = matrix[:, 2] * self.cm                       # where the old axle place is now
        right, ahead = -x, y
        # from the axes of the car now to the axes of the car then
        return np.array([right * np.cos(turn) + ahead * np.sin(turn),
                         -right * np.sin(turn) + ahead * np.cos(turn), turn])


class LiveSpeed:
    """The real speed in cm/s, smoothed. None while it cannot be trusted."""
    WINDOW = 0.35               # seconds
    MIN_MEASURED = 0.6          # share of the pictures in the window

    def __init__(self):
        self.samples, self.value = deque(), None

    def update(self, time, way, measured):
        self.samples.append((time, way, measured))
        while time - self.samples[0][0] > self.WINDOW:
            self.samples.popleft()
        seconds = time - self.samples[0][0]
        if seconds < 0.5 * self.WINDOW or np.mean([s[2] for s in self.samples]) < self.MIN_MEASURED:
            self.value = None
            return
        now = (way - self.samples[0][1]) / seconds
        self.value = now if self.value is None else self.value + 0.4 * (now - self.value)
