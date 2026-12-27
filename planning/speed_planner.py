"""Predictive adaptive speed planning for online track adaptation.

Determines a safe target speed using upcoming visible geometry and vehicle
constraints, rather than reacting only to current curvature.

Does NOT invent physical constants. Uses only parameters from
PurePursuitConfig (described as physically plausible) and explicit
assumptions marked as provisional.

SAFETY: Under extremely poor perception or invalid calibration, the planner
may command speeds near zero. The min_corner_speed_mps parameter is a soft
floor for normal operation, not a hard safety bound. When perception is lost
or critically degraded, the planner falls back to reactive behavior and lets
the controller's SAFE_STOP state machine handle full stops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from perception.interfaces import LanePerception
from planning.calibration import CameraCalibration
from planning.local_path import LocalPathEstimate


@dataclass
class SpeedDecision:
    """Result of predictive speed planning.

    Attributes:
        target_speed_mps: Recommended target speed in m/s.
        brake_recommended: Whether braking should be applied.
        reason: Human-readable reason for the decision.
        confidence: Confidence in the speed decision [0.0, 1.0].
        max_safe_speed_mps: Physics-based maximum safe speed (if computable).
        distance_to_limit_m: Distance at which the speed limit applies (m).
        planner_active: Whether predictive planning produced this decision.
        fallback_reason: Reason if falling back to reactive behavior.
    """

    target_speed_mps: float = 0.0
    brake_recommended: bool = False
    reason: str = "no_data"
    confidence: float = 0.0
    max_safe_speed_mps: Optional[float] = None
    distance_to_limit_m: Optional[float] = None
    planner_active: bool = False
    fallback_reason: str = ""


class AdaptiveSpeedPlanner:
    """Predictive speed planner using upcoming visible geometry.

    Considers upcoming curvature, distance to curves, current speed,
    braking/acceleration limits, steering limits, perception
    confidence/uncertainty, and calibration validity.

    Does NOT invent physical constants. max_lat_acc_mps2 is a provisional
    assumed lateral acceleration limit (NOT measured tire grip).

    Speed floor behavior:
    - min_corner_speed_mps is a soft floor for normal cornering.
    - Under critically degraded perception (confidence < 0.3), target speed
      can drop below min_corner_speed_mps toward 0.05 m/s (creep) to avoid
      over-speeding into unknown geometry.
    - This is intentionally NOT clamped to min_corner_speed_mps in degraded
      states, so the planner can slow sufficiently for safety.
    """

    def __init__(
        self,
        wheelbase_m: float = 0.044,
        max_steer_rad: float = 0.3316,
        max_accel_mps2: float = 1.75,
        max_decel_mps2: float = 3.20,
        max_lat_acc_mps2: float = 2.0,
        min_corner_speed_mps: float = 0.135,
        cruise_speed_mps: float = 0.32,
        straight_boost_mps: float = 0.58,
        creep_speed_mps: float = 0.05,
    ) -> None:
        self.wheelbase_m = wheelbase_m
        self.max_steer_rad = max_steer_rad
        self.max_accel_mps2 = max_accel_mps2
        self.max_decel_mps2 = max_decel_mps2
        self.max_lat_acc_mps2 = max_lat_acc_mps2
        self.min_corner_speed_mps = min_corner_speed_mps
        self.cruise_speed_mps = cruise_speed_mps
        self.straight_boost_mps = straight_boost_mps
        self.creep_speed_mps = creep_speed_mps

        self.min_turning_radius_m = self._compute_min_turning_radius()

    def _compute_min_turning_radius(self) -> float:
        if abs(self.max_steer_rad) < 1e-6:
            return float("inf")
        return self.wheelbase_m / math.tan(self.max_steer_rad)

    def compute(
        self,
        current_speed_mps: float,
        path_estimate: LocalPathEstimate,
        perception: LanePerception,
        dt: float = 1.0 / 30.0,
    ) -> SpeedDecision:
        target_speed = self.cruise_speed_mps
        brake = False
        reason = "clear_path"
        confidence = 0.5
        max_safe = None
        distance_to_limit = None

        if not perception.valid:
            return SpeedDecision(
                target_speed_mps=self.creep_speed_mps,
                brake_recommended=True,
                reason="perception_invalid",
                confidence=0.0,
                planner_active=False,
                fallback_reason="no_valid_perception",
            )

        planner_active = path_estimate.metric_valid and path_estimate.path_confidence > 0.3

        if not planner_active:
            target_speed = min(self.cruise_speed_mps, current_speed_mps + 0.05)
            reason = "reactive_fallback"
            confidence = 0.3
            fallback_reason = (
                "metric_calibration_invalid"
                if not path_estimate.metric_valid
                else "low_path_confidence"
            )
            return SpeedDecision(
                target_speed_mps=target_speed,
                brake_recommended=current_speed_mps > target_speed + 0.02,
                reason=reason,
                confidence=confidence,
                planner_active=False,
                fallback_reason=fallback_reason,
            )

        # --- Predictive cornering speed from physical curvature (1/meters) ---
        max_curv = path_estimate.safe_curvature_1pm
        if max_curv > 1e-6:
            R = 1.0 / max_curv
            v_max_curve = math.sqrt(self.max_lat_acc_mps2 * R)
            max_safe = min(v_max_curve, self.straight_boost_mps)

            dist_to_curve = path_estimate.distance_to_tighter_curve_m
            if dist_to_curve is not None and dist_to_curve > 0:
                v_brake_to_curve = math.sqrt(
                    max(0.0, v_max_curve**2 + 2.0 * self.max_decel_mps2 * dist_to_curve)
                )
                target_speed = min(target_speed, v_brake_to_curve)
                distance_to_limit = dist_to_curve
                if current_speed_mps > v_max_curve + 0.02:
                    brake = True
                    reason = "predictive_braking"
                else:
                    reason = "approaching_curve"
            else:
                target_speed = min(target_speed, v_max_curve)
                reason = "curvature_limit"
        else:
            target_speed = self.straight_boost_mps
            reason = "clear_straight"

        conf_factor = max(0.4, perception.confidence)
        uncertainty_factor = max(0.5, 1.0 - 0.5 * perception.uncertainty)
        target_speed *= conf_factor * uncertainty_factor

        if perception.status != "BOTH_LINES":
            target_speed = min(target_speed, 0.72 * self.cruise_speed_mps)
            if reason == "clear_straight":
                reason = "single_boundary_caution"

        # --- Low confidence: allow speed to drop toward creep, not just floor ---
        if perception.confidence < 0.48:
            conf_ratio = perception.confidence / 0.48  # 1.0 at threshold, 0.0 at zero
            degraded_cap = self.creep_speed_mps + conf_ratio * (
                self.min_corner_speed_mps - self.creep_speed_mps
            )
            target_speed = min(target_speed, degraded_cap)
            if reason not in ("curvature_limit", "predictive_braking"):
                reason = "low_confidence"

        age_s = max(0.0, perception.frame_age_s)
        if age_s > 0.08:
            target_speed *= max(0.50, 1.0 - (age_s - 0.08) * 3.0)
            if age_s > 0.13:
                target_speed = min(target_speed, 0.115)
                reason = "high_latency"

        # --- Clamps: physical ceiling + soft floor ---
        # Upper clamp: never exceed straight_boost or MAX_SPEED_MPS
        target_speed = min(target_speed, self.straight_boost_mps)
        target_speed = max(0.0, min(target_speed, 2.5))

        # Lower clamp: allow near-zero creep under degraded perception,
        # but never negative. min_corner_speed_mps is a soft floor for normal
        # operation only; degraded perception can override it downward.
        if perception.confidence >= 0.48:
            target_speed = max(target_speed, self.min_corner_speed_mps)
        else:
            target_speed = max(target_speed, self.creep_speed_mps)

        confidence = min(
            path_estimate.path_confidence,
            perception.confidence,
            0.9 if path_estimate.metric_valid else 0.5,
        )
        confidence = float(max(0.0, min(1.0, confidence)))

        return SpeedDecision(
            target_speed_mps=target_speed,
            brake_recommended=brake,
            reason=reason,
            confidence=confidence,
            max_safe_speed_mps=max_safe,
            distance_to_limit_m=distance_to_limit,
            planner_active=planner_active,
            fallback_reason="",
        )