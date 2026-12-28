"""Kinematic bicycle model for the RC car.

State: (x, y, heading, speed, steer_angle) in SI units.
Steering convention: positive steer_angle = left turn.
Steering is clamped to +/- MAX_STEER_RAD. Turning radius is derived from
wheelbase and steering angle: R = wheelbase / tan(delta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sim.config import (
    BRAKE_ACCEL_MPS2,
    DRAG_COEFF,
    MAX_SPEED_MPS,
    MAX_STEER_RAD,
    PHYSICS_DT,
    STEER_RETURN_RATE_RAD_S,
    THROTTLE_ACCEL_MPS2,
    WHEELBASE_M,
)


@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0      # rad
    speed: float = 0.0        # m/s, non-negative
    steer_angle: float = 0.0  # rad, positive = left turn


class Vehicle:
    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        heading: float = 0.0,
        speed: float = 0.0,
    ) -> None:
        self.state = VehicleState(x=x, y=y, heading=heading, speed=speed)

    @property
    def turning_radius(self) -> float:
        """Signed turning radius derived from wheelbase and steering angle.

        Positive for left turns, negative for right turns.
        Use abs() or turning_radius_magnitude for a non-negative display value.
        """
        delta = self.state.steer_angle
        if abs(delta) < 1e-9:
            return float("inf")
        return WHEELBASE_M / math.tan(delta)

    @property
    def turning_radius_magnitude(self) -> float:
        """Non-negative turning radius magnitude for display."""
        r = self.turning_radius
        if r == float("inf") or r == float("-inf"):
            return float("inf")
        return abs(r)

    def apply_input(
        self,
        throttle: float,   # [0, 1]
        brake: float,      # [0, 1]
        steer_target: float,  # [-1, 1], positive = left turn target
        dt: float,
    ) -> None:
        """Advance vehicle state by one fixed physics step.

        Keyboard input is converted to throttle/brake/steer_target outside
        this class; this method only integrates the bicycle model.
        """
        # --- steering: move toward target with smooth return-to-center ---
        target_rad = max(-1.0, min(1.0, steer_target)) * MAX_STEER_RAD
        current = self.state.steer_angle
        diff = target_rad - current
        diff = max(-math.pi, min(math.pi, diff))
        max_step = STEER_RETURN_RATE_RAD_S * dt
        self.state.steer_angle = current + max(-max_step, min(max_step, diff))
        self.state.steer_angle = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, self.state.steer_angle))

        # --- longitudinal: throttle, brake, drag; no reverse ---
        accel = 0.0
        if throttle > 0.0:
            accel += THROTTLE_ACCEL_MPS2 * throttle
        if brake > 0.0:
            accel -= BRAKE_ACCEL_MPS2 * brake
        accel -= DRAG_COEFF * self.state.speed
        self.state.speed += accel * dt
        self.state.speed = max(0.0, min(MAX_SPEED_MPS, self.state.speed))

        # --- kinematic bicycle model integration ---
        yaw_rate = self.state.speed * math.tan(self.state.steer_angle) / WHEELBASE_M
        self.state.heading += yaw_rate * dt
        self.state.heading = (self.state.heading + math.pi) % (2.0 * math.pi) - math.pi
        self.state.x += self.state.speed * math.cos(self.state.heading) * dt
        self.state.y += self.state.speed * math.sin(self.state.heading) * dt