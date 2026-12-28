"""Small simulator: a closed track seen by a low front camera."""
import math
from collections import deque

import cv2
import numpy as np

from brain import H, W
from car import CENTER

PPM = 300                       # texture pixels per metre
LANE = 0.20                     # middle line to edge line, metres
CAM_H, PITCH, HFOV = 0.09, math.radians(14), math.radians(95)


def _centre_line(n=900):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = 1.0 + 0.16 * np.sin(2 * t) + 0.07 * np.cos(3 * t)
    return np.stack([1.45 * r * np.cos(t), 1.0 * r * np.sin(t)], axis=1)


class Sim:
    def __init__(self, dark=True, latency_frames=3):
        self.path = _centre_line()
        step = np.linalg.norm(np.diff(self.path, axis=0, append=self.path[:1]), axis=1)
        self.arc = np.concatenate([[0], np.cumsum(step)])
        self.length = float(self.arc[-1])
        self.latency = latency_frames
        self._lo = self.path.min(axis=0) - 0.6
        size = ((self.path.max(axis=0) + 0.6 - self._lo) * PPM).astype(int)
        road, paint, back = ((35, 35, 35), (235, 235, 235), (60, 120, 90)) if dark else \
            ((215, 215, 215), (25, 25, 25), (70, 70, 80))
        tex = np.full((size[1], size[0], 3), back, np.uint8)
        px = ((self.path - self._lo) * PPM).astype(np.int32)
        cv2.polylines(tex, [px], True, road, int(2.3 * LANE * PPM), cv2.LINE_AA)
        normals = np.roll(self.path, -1, axis=0) - np.roll(self.path, 1, axis=0)
        normals = np.stack([-normals[:, 1], normals[:, 0]], axis=1)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        for side in (-LANE, LANE):
            edge = ((self.path + side * normals - self._lo) * PPM).astype(np.int32)
            cv2.polylines(tex, [edge], True, paint, 5, cv2.LINE_AA)
        for i in range(len(px)):
            if (self.arc[i] % 0.16) < 0.09:
                cv2.line(tex, tuple(map(int, px[i])), tuple(map(int, px[(i + 1) % len(px)])), paint, 6, cv2.LINE_AA)
        self.tex = tex
        self.reset()

    def reset(self):
        self.x, self.y = self.path[0]
        d = self.path[3] - self.path[0]
        self.heading = math.atan2(d[1], d[0])
        self.progress, self.laps, self.off_events, self.time = 0.0, 0, 0, 0.0
        self.lap_time = None
        self._index, self._off = 0, False
        self._buffer = deque(maxlen=self.latency + 1)

    def _render(self):
        f = (W / 2) / math.tan(HFOV / 2)
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        fwd = np.array([ch * math.cos(PITCH), sh * math.cos(PITCH), -math.sin(PITCH)])
        right = np.array([sh, -ch, 0.0])
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        t = -R @ np.array([self.x, self.y, CAM_H])
        ground_to_img = K @ np.column_stack([R[:, 0], R[:, 1], t])
        tex_to_ground = np.array([[1 / PPM, 0, self._lo[0]], [0, 1 / PPM, self._lo[1]], [0, 0, 1.0]])
        img = cv2.warpPerspective(self.tex, ground_to_img @ tex_to_ground, (W, H), borderValue=(90, 100, 105))
        horizon = int(H / 2 - f * math.tan(PITCH))
        img[:max(0, horizon + 3)] = (160, 150, 140)
        return img

    def camera(self):
        """Frame as the laptop would see it: a few frames late."""
        self._buffer.append(self._render())
        return self._buffer[0]

    def step(self, steer_byte, throttle_byte, dt, brake_byte=CENTER):
        wheel = (128 - steer_byte) / 64 * math.radians(30)      # + = left
        speed = max(0, throttle_byte - 128) * 0.035
        for _ in range(4):
            h = dt / 4
            self.heading += speed / 0.09 * math.tan(wheel) * h
            self.x += speed * math.cos(self.heading) * h
            self.y += speed * math.sin(self.heading) * h
        self.time += dt
        dist = np.hypot(self.path[:, 0] - self.x, self.path[:, 1] - self.y)
        i = int(dist.argmin())
        delta = self.arc[i] - self.arc[self._index]
        delta -= self.length * round(delta / self.length)
        self.progress += delta
        self._index = i
        off = bool(dist[i] > LANE)
        self.off_events += off and not self._off
        self._off = off
        if self.progress >= self.length * (self.laps + 1):
            self.laps += 1
            if self.lap_time is None:
                self.lap_time = self.time
