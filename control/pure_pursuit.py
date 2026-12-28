"""Adaptive Pure Pursuit controller with speed planning & fault recovery (WP3).

Uses ONLY LanePerception output (+ scalar speed + dt + frame_age_s).
Never accesses simulator ground truth.

Speed planning factors:
- Straight-line acceleration when path is straight, wide, confident, and fresh
- Braking / slowing before sharp turns (curvature + heading + steer demand)
- Narrow-lane caution (detected_lane_width_norm < 0.85)
- Confidence & temporal stability scaling
- Frame age / latency adaptation
- Physically plausible acceleration/deceleration rate limits

Fault & perception-loss recovery state machine:
- STALE_HOLD:     uses last valid perception only within max_stale_s (0.25 s)
- RECOVERY_SLOW:  decays steering while creeping briefly (0.25..0.85 s)
- SAFE_STOP:      commands full brake (throttle=0, brake=1) if unrecovered (>0.85 s)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from typing import Optional

from perception.interfaces import LanePerception


@dataclass
class ControlCommand:
    """Command emitted by the autonomous controller."""

    steer: float              # [-1.0, +1.0], + = left
    throttle: float           # [0.0, 1.0]
    brake: float              # [0.0, 1.0]
    target_speed_mps: float   # desired forward speed
    mode: str                 # STRAIGHT_ACCEL | TRACKING | CAUTION_CURVE | LOW_CONF | STALE_HOLD | RECOVERY_SLOW | SAFE_STOP
    # Optional planner integration fields (WP4 - online track adaptation).
    # Preserve backward compatibility: defaults mean "planner not active".
    planner_active: bool = False
    planner_speed_cap_mps: Optional[float] = None
    planner_reason: str = ""
    planner_confidence: float = 0.0
    planner_fallback_reason: str = ""
    path_uncertainty: float = 1.0
    metric_valid: bool = False


@dataclass
class PurePursuitConfig:
    """Tunable gains and adaptive speed-planner limits."""

    config_id: str = "baseline"
    k_lat: float = 1.5
    k_hdg: float = 0.62
    k_curv: float = 0.16
    k_d: float = 0.10
    steer_ema: float = 0.68
    cruise_speed_mps: float = 0.32     # nominal target speed
    straight_boost_mps: float = 0.58   # max speed on clear, confident straights
    min_corner_speed_mps: float = 0.135
    low_conf_speed_mps: float = 0.11
    recovery_speed_mps: float = 0.20
    low_conf_threshold: float = 0.48
    curve_brake_gain: float = 0.85     # predictive braking sensitivity to curvature/heading
    max_stale_s: float = 0.25          # max time to coast on recent valid perception
    max_recovery_s: float = 5.0        # extended recovery window to re-acquire line
    lost_steer_decay: float = 0.90
    max_accel_mps2: float = 1.75       # physically plausible speed ramp-up (<= THROTTLE_ACCEL_MPS2=2.0)
    max_decel_mps2: float = 3.20       # braking ramp-down (<= BRAKE_ACCEL_MPS2=4.0)
    speed_kp: float = 2.6
    brake_kp: float = 2.2
    max_throttle: float = 1.00         # allow up to 100% throttle on clear straights
    # Vehicle geometry used only for latency prediction. These are shared
    # SIM/REAL controller parameters, not simulator state. Values are the
    # S13b-reported/provisional Ex4 geometry until physically measured.
    wheelbase_m: float = 0.044         # PROVISIONAL / S13b-reported (not measured on Ex4)
    max_steer_rad: float = math.radians(19.0)  # PROVISIONAL / S13b-reported

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PurePursuitConfig":
        valid_keys = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def load_json(cls, path: str) -> "PurePursuitConfig":
        with open(path, "r") as f:
            data = json.load(f)
        if "best_params" in data:
            data = data["best_params"]
        return cls.from_dict(data)


class PurePursuitController:
    """Adaptive Pure Pursuit controller with safe perception-loss recovery."""

    def __init__(self, config: PurePursuitConfig | None = None) -> None:
        self.cfg = config or PurePursuitConfig()
        self._last_steer: float = 0.0
        self._prev_lat_err: float = 0.0
        self._prev_status: str = ""
        self._has_prev: bool = False
        self._last_valid_perception: Optional[LanePerception] = None
        self._time_since_valid_s: float = 0.0
        self._planned_speed_mps: float = 0.0
        self.safety_interventions: int = 0
        self._in_safety_state: bool = False

    def reset(self) -> None:
        self._last_steer = 0.0
        self._prev_lat_err = 0.0
        self._prev_status = ""
        self._has_prev = False
        self._last_valid_perception = None
        self._time_since_valid_s = 0.0
        self._planned_speed_mps = 0.0
        self.safety_interventions = 0
        self._in_safety_state = False

    def _ramp_speed(self, desired: float, dt: float) -> float:
        if desired > self._planned_speed_mps:
            self._planned_speed_mps = min(
                desired, self._planned_speed_mps + self.cfg.max_accel_mps2 * dt
            )
        else:
            self._planned_speed_mps = max(
                desired, self._planned_speed_mps - self.cfg.max_decel_mps2 * dt
            )
        return self._planned_speed_mps

    def compute(
        self,
        perception: LanePerception,
        current_speed_mps: float = 0.0,
        dt: float = 1.0 / 30.0,
    ) -> ControlCommand:
        cfg = self.cfg
        dt_safe = max(1e-3, float(dt))

        # --- Case 1: Invalid / missing perception -> bounded recovery state machine ---
        if not perception.valid:
            self._time_since_valid_s += dt_safe
            if not self._in_safety_state:
                self.safety_interventions += 1
                self._in_safety_state = True

            if (
                self._last_valid_perception is not None
                and self._time_since_valid_s <= cfg.max_stale_s
            ):
                # Short-horizon stale hold with immediate speed reduction
                steer = self._last_steer * 0.96
                self._last_steer = steer
                target_speed = self._ramp_speed(cfg.low_conf_speed_mps, dt_safe)
                throttle, brake = self._speed_control(current_speed_mps, target_speed)
                return ControlCommand(
                    steer=steer,
                    throttle=throttle,
                    brake=brake,
                    target_speed_mps=target_speed,
                    mode="STALE_HOLD",
                )

            if self._time_since_valid_s <= cfg.max_recovery_s:
                steer = self._last_steer * cfg.lost_steer_decay
                self._last_steer = steer
                target_speed = self._ramp_speed(cfg.recovery_speed_mps, dt_safe)
                throttle, brake = self._speed_control(current_speed_mps, target_speed)
                return ControlCommand(
                    steer=steer,
                    throttle=throttle,
                    brake=brake,
                    target_speed_mps=target_speed,
                    mode="RECOVERY_SLOW",
                )

            # Unrecovered perception outage -> SAFE_STOP
            self._last_steer *= 0.85
            self._planned_speed_mps = 0.0
            return ControlCommand(
                steer=self._last_steer,
                throttle=0.0,
                brake=1.0,
                target_speed_mps=0.0,
                mode="SAFE_STOP",
            )

        # --- Case 2: Valid perception ---
        self._time_since_valid_s = max(0.0, float(getattr(perception, "frame_age_s", 0.0)))
        self._last_valid_perception = perception
        self._in_safety_state = False

        lat = perception.lateral_error_norm
        hdg = perception.heading_error_rad
        curv = perception.curvature_est

        # Kinematic bicycle latency compensation (WP4):
        # Uses ONLY frame_age_s, scalar speed, last steer command, and vehicle
        # wheelbase/max_steer (zero simulator ground truth).
        age_s = max(0.0, float(getattr(perception, "frame_age_s", 0.0)))
        if age_s > 0.02 and current_speed_mps > 0.01:
            ds_lag = current_speed_mps * min(0.25, age_s)
            delta_rad = max(-1.0, min(1.0, self._last_steer)) * cfg.max_steer_rad
            dpsi_lag = ds_lag * math.tan(delta_rad) / max(1e-3, cfg.wheelbase_m)
            # Limit compensation to prevent oscillating steer commands from
            # destabilizing heading/lateral estimates
            max_hdg_adj = 0.4
            max_lat_adj = 0.4
            hdg_adj = max(-max_hdg_adj, min(max_hdg_adj, -1.00 * dpsi_lag))
            lat_adj = max(-max_lat_adj, min(max_lat_adj, -0.80 * dpsi_lag))
            hdg = max(-1.3, min(1.3, hdg + hdg_adj))
            lat = max(-1.2, min(1.2, lat + lat_adj))

        cur_status = getattr(perception, "status", "BOTH_LINES")
        if self._has_prev and cur_status == self._prev_status:
            d_lat = max(-3.0, min(3.0, (lat - self._prev_lat_err) / dt_safe))
        else:
            d_lat = 0.0
        self._prev_lat_err = lat
        self._prev_status = cur_status
        self._has_prev = True

        # Latency-aware lateral gain damping when frame age is elevated;
        # narrow-lane centering boost when detected corridor is narrower.
        width_norm = max(0.5, min(1.3, float(getattr(perception, "detected_lane_width_norm", 1.0))))
        lat_lag_scale = max(0.48, 1.0 - 3.6 * max(0.0, age_s - 0.05))
        d_scale = 0.25 if age_s > 0.11 else 1.0
        lat_gain = cfg.k_lat * lat_lag_scale * (1.0 if width_norm < 0.86 else 1.0)
        # Reduce steering gain when perception uncertainty is high, so that a
        # biased lateral-error estimate (e.g. Omega-wall confusion) cannot
        # drive the vehicle further off-track.
        uncertainty = float(getattr(perception, "uncertainty", 0.0))
        lat_gain *= max(0.5, 1.0 - uncertainty)

        raw_steer = (
            lat_gain * lat
            + cfg.k_hdg * hdg
            + cfg.k_curv * curv
            + (cfg.k_d * d_scale) * d_lat
        )
        raw_steer = max(-1.0, min(1.0, raw_steer))
        steer = cfg.steer_ema * raw_steer + (1.0 - cfg.steer_ema) * self._last_steer
        steer = max(-1.0, min(1.0, steer))
        self._last_steer = steer

        # --- Transparent Adaptive Speed Planner ---
        # Combine immediate steering demand with predictive lookahead curvature/heading
        # and physical stopping distance v^2 / (2 * a_decel).
        predictive_curv = cfg.curve_brake_gain * max(abs(hdg) / 0.90, abs(curv) / 1.10)
        turn_severity = min(
            1.0,
            max(abs(steer) * 0.95, predictive_curv),
        )
        stability = max(0.2, min(1.0, float(getattr(perception, "temporal_stability", 1.0))))
        width_norm = max(0.5, min(1.3, float(getattr(perception, "detected_lane_width_norm", 1.0))))
        status = getattr(perception, "status", "BOTH_LINES")

        # Accelerate on clear, stable straights & corner exits
        straight_clear = (
            status == "BOTH_LINES"
            and abs(hdg) < 0.42
            and abs(curv) < 0.44
            and abs(steer) < 0.30
            and abs(lat) < 0.30
            and perception.confidence >= 0.50
            and stability >= 0.55
            and age_s < 0.10
            and width_norm >= 0.84
        )
        if straight_clear:
            desired_speed = max(cfg.cruise_speed_mps, cfg.straight_boost_mps)
            mode = "STRAIGHT_ACCEL"
        else:
            corner_speed = cfg.cruise_speed_mps - turn_severity * (
                cfg.cruise_speed_mps - cfg.min_corner_speed_mps
            )
            # Physical stopping distance check: (v^2 - v_corner^2) / (2 * a_decel)
            d_stop_m = max(0.0, current_speed_mps * current_speed_mps - corner_speed * corner_speed) / (
                2.0 * max(0.5, cfg.max_decel_mps2)
            )
            if turn_severity > 0.48 or abs(steer) > 0.42 or d_stop_m >= 0.020:
                desired_speed = corner_speed
                mode = "CAUTION_CURVE"
            else:
                desired_speed = max(corner_speed, 0.94 * cfg.cruise_speed_mps)
                mode = "TRACKING"

        # Narrow-lane caution: slow down more in corners & boost centering gain
        if width_norm < 0.86:
            desired_speed *= max(0.50, (width_norm / 0.86) ** 1.7)
            if turn_severity > 0.35:
                desired_speed = min(desired_speed, 0.108)

        # Temporal stability & latency scaling
        desired_speed *= (0.72 + 0.28 * stability)
        if age_s > 0.08:
            desired_speed *= max(0.50, 1.0 - (age_s - 0.08) * 3.0)
            if age_s > 0.13:
                desired_speed = min(desired_speed, 0.115)

        # Single-boundary or dashed-only fallback: do not surge speed without dual lock
        if getattr(perception, "status", "BOTH_LINES") != "BOTH_LINES":
            desired_speed = min(desired_speed, 0.72 * cfg.cruise_speed_mps)

        # Low-confidence cap
        if perception.confidence < cfg.low_conf_threshold:
            conf_factor = max(0.0, perception.confidence / max(1e-3, cfg.low_conf_threshold))
            desired_speed = min(
                desired_speed,
                cfg.low_conf_speed_mps
                + conf_factor * (cfg.min_corner_speed_mps - cfg.low_conf_speed_mps),
            )
            mode = "LOW_CONF"

        target_speed = self._ramp_speed(desired_speed, dt_safe)
        throttle, brake = self._speed_control(current_speed_mps, target_speed)
        return ControlCommand(
            steer=steer,
            throttle=throttle,
            brake=brake,
            target_speed_mps=target_speed,
            mode=mode,
        )

    def _speed_control(self, current: float, target: float) -> tuple[float, float]:
        if target <= 1e-4:
            return 0.0, 1.0
        err = target - current
        if err >= -0.02:
            throttle = max(0.0, min(self.cfg.max_throttle, self.cfg.speed_kp * err + 0.14))
            brake = 0.0
        else:
            throttle = 0.0
            brake = max(0.0, min(1.0, self.cfg.brake_kp * (-err)))
        return throttle, brake
