"""FPV camera: turns the flat top-view image into the view from the car."""
import math

import cv2
import numpy as np

MARGIN_CM = 40        # floor drawn around the track
ROOM_DEG = (-4, 62)   # lowest and highest angle in the room picture
ROOM_PX = 10          # pixels per degree in the room picture
FLOOR = {"printed": (150, 160, 165), "board": (62, 68, 78)}


def draw_room(floor):
    """A simple made-up classroom, 360 degrees around the car."""
    rng = np.random.default_rng(7)
    low, high = ROOM_DEG
    w, h = 360 * ROOM_PX, (high - low) * ROOM_PX
    row = lambda deg: int((high - deg) * ROOM_PX)
    room = np.full((h, w, 3), (178, 186, 190), np.uint8)
    room[:row(38)] = (205, 210, 212)
    for x in range(60, w, 520):                                  # lamps, windows
        cv2.rectangle(room, (x, row(56)), (x + 170, row(52)), (250, 250, 250), -1)
        cv2.rectangle(room, (x + 230, row(34)), (x + 420, row(18)), (240, 235, 225), -1)
        cv2.rectangle(room, (x + 230, row(34)), (x + 420, row(18)), (90, 90, 95), 5)
    x = 0
    while x < w - 330:
        kind, width = rng.integers(0, 3), int(rng.integers(190, 330))
        if kind == 0:                                            # cupboard
            color = tuple(int(c) for c in rng.integers(-15, 15) + np.array([92, 142, 176]))
            cv2.rectangle(room, (x, row(rng.integers(16, 26))), (x + width, row(-.8)), color, -1)
            cv2.line(room, (x + width // 2, row(16)), (x + width // 2, row(-.8)), (60, 95, 120), 3)
        elif kind == 1:                                          # desk with legs
            cv2.rectangle(room, (x, row(12)), (x + width, row(-.8)), (95, 105, 112), -1)
            cv2.rectangle(room, (x, row(15)), (x + width, row(12.5)), (75, 110, 140), -1)
            for leg in (x + 8, x + width // 2, x + width - 8):
                cv2.line(room, (leg, row(12.5)), (leg, row(-.8)), (35, 35, 38), 8)
        else:                                                    # chair, boxes
            cv2.rectangle(room, (x + 20, row(20)), (x + 100, row(10)), (120, 60, 35), -1)
            cv2.rectangle(room, (x + 10, row(8)), (x + 120, row(6)), (45, 40, 40), -1)
            cv2.line(room, (x + 65, row(7)), (x + 65, row(-.5)), (40, 40, 42), 9)
            cv2.rectangle(room, (x + 140, row(5)), (x + width, row(-.8)), (45, 48, 50), -1)
        x += width + int(rng.integers(10, 130))
    room[row(-.8):] = floor
    return cv2.GaussianBlur(room, (0, 0), 1.5)


class Camera:
    def __init__(self, cfg, track, color_gain=(1, 1, 1)):
        self.cfg = cfg
        self.w, self.h = cfg["width"], cfg["height"]
        self.floor = FLOOR.get(track.name, (120, 120, 120))
        self.room = draw_room(self.floor)
        self.scale = track.px_per_cm
        m = int(MARGIN_CM * self.scale)
        # The real camera shows other tones than the phone photo.
        image = np.clip(track.image * np.float32(color_gain), 0, 255).astype(np.uint8)
        self.world = cv2.copyMakeBorder(image, m, m, m, m,
                                        cv2.BORDER_CONSTANT, value=self.floor)
        self.world_half = cv2.resize(self.world, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)

        # Which direction does every pixel look at?
        right, down, ahead = self._rays(np.arange(self.h) + 0.0)
        level = np.hypot(right, ahead)
        slope = down / level
        below = slope * 150 > cfg["height_cm"]        # ground closer than 150 cm
        first = int(np.argmax(below.any(axis=1)))
        last_room = self.h - int(np.argmax((~below).any(axis=1)[::-1]))
        elevation = -np.degrees(np.arctan(slope[:last_room]))
        self.room_y = ((ROOM_DEG[1] - elevation) * ROOM_PX).astype(np.float32)
        self.room_x = (np.degrees(np.arctan2(right, ahead))[:last_room] * ROOM_PX
                       ).astype(np.float32)
        self.last_room = last_room
        self.below = below[first:last_room].astype(np.uint8)
        self.first = first

        # Far rows cover a lot of ground, so average several samples per pixel.
        split = min(self.h, first + 50)
        self.bands = [self._band(first, split, 6, self.world_half, .5),
                      self._band(split, self.h, 2, self.world, 1.0)]
        rng = np.random.default_rng()
        self.rng = rng
        self.noise = (rng.normal(0, max(cfg["noise"], 1e-6), (self.h + 64, self.w + 64, 1))
                      * np.ones(3)).astype(np.int8)

    def _rays(self, rows):
        c = self.cfg
        u, v = np.meshgrid((np.arange(self.w) - (self.w - 1) / 2) / c["focal_px"],
                           (rows - (self.h - 1) / 2) / c["focal_px"])
        k = 1 + c["distortion_k1"] * (u * u + v * v)      # wide lens
        u, v = u * k, v * k
        r = math.radians(c["roll_deg"])
        u, v = u * math.cos(r) + v * math.sin(r), v * math.cos(r) - u * math.sin(r)
        p = math.radians(c["pitch_down_deg"])
        return u, v * math.cos(p) + math.sin(p), math.cos(p) - v * math.sin(p)

    def _band(self, top, bottom, samples, texture, factor):
        rows = np.arange(top, bottom, 1 / samples) + 0.5 / samples - 0.5
        right, down, ahead = self._rays(rows)
        depth = self.cfg["height_cm"] / np.maximum(down, 1e-3)
        k = self.scale * factor
        ground = np.dstack([ahead * depth * k, right * depth * k]).astype(np.float32)
        return top, bottom, texture, factor, ground

    def render(self, x, y, heading):
        """Picture seen by a car whose rear axle is at (x, y), in cm."""
        c, s = math.cos(heading), math.sin(heading)
        cx = (x + self.cfg["forward_cm"] * c + MARGIN_CM) * self.scale
        cy = (y + self.cfg["forward_cm"] * s + MARGIN_CM) * self.scale
        frame = np.empty((self.h, self.w, 3), np.uint8)
        for top, bottom, texture, factor, ground in self.bands:
            place = np.array([[c, -s, cx * factor], [s, c, cy * factor]])
            view = cv2.remap(texture, cv2.transform(ground, place), None, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=self.floor)
            frame[top:bottom] = cv2.resize(view, (self.w, bottom - top),
                                           interpolation=cv2.INTER_AREA)
        room_x = (self.room_x + math.degrees(heading) * ROOM_PX) % (360 * ROOM_PX)
        room = cv2.remap(self.room, room_x.astype(np.float32), self.room_y,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frame[:self.first] = room[:self.first]
        cv2.copyTo(room[self.first:], 1 - self.below, frame[self.first:self.last_room])

        if self.cfg["blur_px"] > 0:
            frame = cv2.GaussianBlur(frame, (0, 0), self.cfg["blur_px"])
        if self.cfg["noise"] > 0:
            i, j = self.rng.integers(0, 64, 2)
            frame = cv2.add(frame, self.noise[i:i + self.h, j:j + self.w], dtype=cv2.CV_8U)
        return frame
