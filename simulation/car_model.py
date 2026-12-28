"""Car model: position, heading, steering limits and delays."""
import math
from collections import deque

import numpy as np


CURVE = [[-1, -.063], [-.8, -.046], [-.4, -.016], [-.2, -.009], [0, .002], [.2, .019], [.4, .049], [.6, .070], [.8, .085], [1, .096]]


class Car:
    """Moves the middle of the rear axle. Lengths in cm, angles in radians.

    x points right and y points down, like the pixels of the top-view image,
    so a growing heading means turning right.
    """

    def __init__(self, car_cfg, delay_cfg, x, y, heading):
        self.cfg = car_cfg
        self.command_delay = delay_cfg["command_s"]
        self.x, self.y, self.heading = x, y, heading
        self.speed = 0.0          # cm/s
        self.steer = 0.0          # -1 = full left, +1 = full right
        self.time = 0.0
        self.active = (50.0, 0.0)
        self.queue = deque()      # commands on their way to the car

    def command(self, wheel, speed):
        """Send Wheel % (50 = straight) and Speed %. Arrives after the delay."""
        wheel = min(100.0, max(0.0, float(wheel)))
        speed = min(100.0, max(-100.0, float(speed)))    # below 0 = backward
        self.queue.append((self.time + self.command_delay, wheel, speed))

    def update(self, dt):
        while self.queue and self.queue[0][0] <= self.time + 1e-9:
            _, *self.active = self.queue.popleft()
        wheel, speed = self.active
        c = self.cfg

        # Motor and steering do not react instantly.
        points = c.get("speed_points", [[0, 0], [100, c["max_speed_cm_s"]]])
        power = max(abs(speed) - c.get("turn_drag_percent", 0) * self.steer ** 2, 0)
        power *= c.get("battery", 1.0)
        if abs(self.speed) < 1.5 and power < c.get("stick_percent", 0):
            power = 0
        goal = math.copysign(float(np.interp(power, *zip(*points))), speed)
        self.speed += (goal - self.speed) * \
            (1 - math.exp(-dt / c["speed_response_s"]))
        wheel = min(100.0, max(0.0, wheel + c["steering_off_center"]))
        self.steer += ((wheel - 50) / 50 - self.steer) * \
            (1 - math.exp(-dt / c["steering_response_s"]))

        side = "right" if self.steer > 0 else "left"
        radius = c[f"turning_diameter_{side}_cm"] / 2
        turn = self.speed * dt * self.steer / radius
        if c.get("curve"):
            turn = self.speed * dt * float(np.interp(self.steer, *zip(*CURVE)))
        middle = self.heading + turn / 2
        self.x += self.speed * dt * math.cos(middle)
        self.y += self.speed * dt * math.sin(middle)
        self.heading += turn
        self.time += dt

    @property
    def pose(self):
        return self.x, self.y, self.heading

    def body_center(self):
        half = self.cfg["wheelbase_cm"] / 2
        return (self.x + half * math.cos(self.heading),
                self.y + half * math.sin(self.heading))

    def wheels(self):
        """Ground position of the four wheels."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        half = self.cfg["width_cm"] / 2
        return [(self.x + f * c - r * s, self.y + f * s + r * c)
                for f in (0.0, self.cfg["wheelbase_cm"]) for r in (-half, half)]
