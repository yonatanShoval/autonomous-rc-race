"""The simulator: Wheel % and Speed % in, FPV frame out.

    sim = Simulator("board2")           # or "board1", "board3"
    frame = sim.reset()
    frame = sim.step(wheel=50, speed=30)
    print(sim.results())
"""
import tomllib
from collections import deque
from pathlib import Path

from camera import Camera
from car_model import Car
from track import Referee, Track

CONFIG = Path(__file__).resolve().parent / "config.toml"
PHYSICS_STEPS = 8          # small movement steps per video frame


def load_config(path=CONFIG, profile=None):
    """profile: which car to simulate; None = the one chosen in the file."""
    cfg = tomllib.loads(Path(path).read_text("utf-8"))
    values = dict(cfg["car_profiles"][profile or cfg["car"]["profile"]])
    cfg["delay"].update(values.pop("delay", {}))
    cfg["car"].update(values)
    return cfg


class Simulator:
    def __init__(self, track_name="board2", config=None):
        self.cfg = config or load_config()
        track_cfg = self.cfg["tracks"][track_name]
        self.track = Track(track_name, track_cfg)
        self.camera = Camera(self.cfg["camera"], self.track, track_cfg["color_gain_bgr"])
        self.dt = 1 / self.cfg["camera"]["fps"]
        self.reset()

    def reset(self):
        """Put the car just behind the start line. Returns the first frame."""
        x, y, heading = self.track.pose_at(-self.cfg["rules"]["start_behind_line_cm"])
        self.car = Car(self.cfg["car"], self.cfg["delay"], x, y, heading)
        self.referee = Referee(self.track, self.cfg["rules"], *self.car.body_center())
        self.history = deque([(0.0, self.car.pose)])
        return self.camera.render(*self.car.pose)

    def step(self, wheel, speed):
        """Drive for one video frame and return what the computer sees."""
        self.move(wheel, speed)
        # The picture is late: show where the car was `video_s` seconds ago.
        seen = self.car.time - self.cfg["delay"]["video_s"] + 1e-9
        while len(self.history) > 1 and self.history[1][0] <= seen:
            self.history.popleft()
        return self.camera.render(*self.history[0][1])

    def move(self, wheel, speed):
        """Drive for one video frame, without a picture."""
        self.car.command(wheel, speed)
        dt = self.dt / PHYSICS_STEPS
        for _ in range(PHYSICS_STEPS):
            self.car.update(dt)
            self.referee.update(self.car, dt)
            self.history.append((self.car.time, self.car.pose))

    def results(self):
        return {"time_s": round(self.car.time, 2), **self.referee.results()}
