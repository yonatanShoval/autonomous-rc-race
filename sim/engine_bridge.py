"""Adapter between UnifiedSimulator and the original Engine's sim interface.

Engine expects a sim object with:
  .camera()          -> BGR uint8 frame (H, W, 3)
  .step(steer_byte, throttle_byte, dt) -> advance physics one step
  .reset()           -> reset to start
  .laps              -> int lap count
  .off_events        -> int off-track event count
  .lap_time          -> float seconds of last lap or None
  .time              -> float elapsed simulation time

UnifiedSimulator has a different interface. This bridge maps between them
without replacing UnifiedSimulator's physics, camera, or track geometry.

Steering sign convention:
- Engine byte:   steer_byte = 128 - steer_norm * 64  (+steer_norm = left)
- Vehicle:       +steer_angle = left turn
- Bridge:        steer_norm = -(steer_byte - 128) / 64
"""

from __future__ import annotations

import math

from car import CENTER, MAX_THROTTLE


class SimEngineBridge:
    """Adapts UnifiedSimulator to the original Engine's sim interface."""

    def __init__(self, unified_sim):
        self._sim = unified_sim
        self.laps = 0
        self.off_events = 0
        self.lap_time = None
        self.time = 0.0
        # Exposed for Engine speed-control layer
        self._target_speed_mps = 0.0
        self._current_speed_mps = 0.0

    def camera(self):
        """Return BGR uint8 frame (H, W, 3) from UnifiedSimulator's camera."""
        frame = self._sim.camera.capture()
        return frame.image

    def step(self, steer_byte, throttle_byte, dt, brake_byte=CENTER):
        """Advance UnifiedSimulator physics by dt seconds.

        Converts Engine byte commands to normalized [-1,1] / [0,1] values.
        Substeps at PHYSICS_DT to avoid double-stepping.
        """
        from sim.config import PHYSICS_DT

        # Convert byte to normalized steer: + = left (Vehicle convention)
        steer_norm = -(steer_byte - CENTER) / 64.0
        steer_norm = max(-1.0, min(1.0, steer_norm))

        # Convert byte to normalized throttle [0,1]
        throttle_norm = max(0, throttle_byte - CENTER) / float(MAX_THROTTLE - CENTER)
        throttle_norm = max(0.0, min(1.0, throttle_norm))

        # Convert byte to normalized brake [0,1]
        brake_norm = max(0, brake_byte - CENTER) / float(MAX_THROTTLE - CENTER)
        brake_norm = max(0.0, min(1.0, brake_norm))

        # Expose for speed-control layer
        self._current_speed_mps = self._sim.vehicle.state.speed
        self._target_speed_mps = throttle_norm * 0.34  # reference cruise

        # Step physics at fixed PHYSICS_DT substeps
        steps = max(1, int(round(dt / PHYSICS_DT)))
        sub_dt = dt / steps
        for _ in range(steps):
            self._sim.actuator.send_command(steer_norm, throttle_norm, brake_norm)
            self._sim.actuator.step_physics(sub_dt)
            self._sim.sim_time_s += sub_dt

        self.time += dt

        # Sync lap and off-track metrics from UnifiedSimulator
        m = self._sim.metrics
        self.laps = m.laps
        self.off_events = m.off_track_events
        if m.lap_times_s:
            self.lap_time = m.lap_times_s[-1]

    def reset(self):
        self._sim.reset()
        self.laps = 0
        self.off_events = 0
        self.lap_time = None
        self.time = 0.0
        self._target_speed_mps = 0.0
        self._current_speed_mps = 0.0