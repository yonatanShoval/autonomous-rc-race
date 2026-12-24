"""A car that exists only on this computer, for rehearsals and tests.

`fake_config` plays a recorded video. `FakeWorld` also reacts: it moves when the
motor value is high enough, and its camera sees the picture change, with delays.
"""
import threading
import time
from collections import deque

import cv2
import numpy as np

from test_car_link import FakeCar, FakeStream


def fake_config(car_cfg, video):
    """Car settings that lead to a fake car, which plays this video."""
    car, stream = FakeCar(), FakeStream(video)
    car.show = True
    return {**car_cfg, "car_ip": "127.0.0.1", "control_port": car.port, "video_url": stream.url}


class FakeWorld:
    FPS = 25

    def __init__(self, moves_at=133, video_delay=0.12, command_delay=0.08):
        self.car = FakeCar()
        self.moves_at, self.video_delay, self.command_delay = moves_at, video_delay, command_delay
        self.on = True                      # False = the video is lost
        self.position, self.screen = 0.0, None      # screen: brightness of a flashing laptop
        self.history = deque([(time.perf_counter(), 0.0, None)], maxlen=600)
        noise = np.random.default_rng(1).integers(0, 255, (60, 400), np.uint8)
        self.wall = cv2.resize(noise, (8000, 478), interpolation=cv2.INTER_CUBIC)
        self.closed = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = time.perf_counter()
        while not self.closed:
            time.sleep(0.005)
            now = time.perf_counter()
            throttle = 128
            for sent, _, value in reversed(self.car.packets):
                if sent <= now - self.command_delay:
                    throttle = value
                    break
            if throttle >= self.moves_at:
                self.position += 300 * (now - last)     # pixels
            last = now
            self.history.append((now, self.position, self.screen))

    def image(self):
        """What the camera saw `video_delay` ago."""
        then = time.perf_counter() - self.video_delay
        seen = next((h for h in reversed(list(self.history)) if h[0] <= then), self.history[0])
        x = int(seen[1]) % 7000
        picture = self.wall[:, x:x + 848]
        if seen[2] is not None:
            picture = (0.3 * picture + 0.6 * seen[2]).astype(np.uint8)
        return cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)

    # The same functions as cv2.VideoCapture, for CarVideo
    def open(self, url):
        return self

    def read(self):
        time.sleep(1 / self.FPS)
        return (True, self.image()) if self.on else (False, None)

    def release(self):
        pass

    def close(self):
        self.closed = True
        self.car.close()


class WorldStream(FakeStream):
    """The camera of a FakeWorld as a network stream, for the connection check."""

    def __init__(self, world):
        self.world = world
        super().__init__()

    def images(self, capture):
        while True:
            yield self.world.image()
