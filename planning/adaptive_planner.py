"""Integration layer for online track adaptation.

Coordinates local path understanding, predictive speed planning, and the
existing steering controller into a single closed-loop control command.

The steering command always comes from PurePursuitController (steering
authority). The speed planner may cap the target speed predictively. The
final command is always within vehicle and actuator limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from control.pure_pursuit import ControlCommand, PurePursuitController
from perception.interfaces import LanePerception
from planning.calibration import CalibrationProvider
from planning.local_path import LocalPathEstimate, LocalPathPlanner
from planning.speed_planner import AdaptiveSpeedPlanner, SpeedDecision


@dataclass
class AdaptiveControlCommand(ControlCommand):
    """Control command with explicit planning status.

    Extends ControlCommand with planner information for observability.
    All new fields are optional with defaults preserving backward compatibility.
    """

    planner_active: bool = False
    planner_speed_cap_mps: Optional[float] = None
    planner_reason: str = ""
    planner_confidence: float = 0.0
    planner_fallback_reason: str = ""
    path_uncertainty: float = 1.0
    metric_valid: bool = False


class AdaptivePlanner:
    def __init__(
        self,
        controller: PurePursuitController,
        calibration_provider: CalibrationProvider,
        image_width_px: int = 848,
        image_height_px: int = 478,
        enable_predictive_speed: bool = True,
    ) -> None:
        self._controller = controller
        self._calibration_provider = calibration_provider
        self._enable_predictive_speed = enable_predictive_speed
        self._image_w = image_width_px
        self._image_h = image_height_px

        self._path_planner = LocalPathPlanner(
            calibration_provider=calibration_provider,
            image_width_px=image_width_px,
            image_height_px=image_height_px,
        )
        self._speed_planner = AdaptiveSpeedPlanner(
            wheelbase_m=controller.cfg.wheelbase_m,
            max_steer_rad=controller.cfg.max_steer_rad,
            max_accel_mps2=controller.cfg.max_accel_mps2,
            max_decel_mps2=controller.cfg.max_decel_mps2,
            min_corner_speed_mps=controller.cfg.min_corner_speed_mps,
            cruise_speed_mps=controller.cfg.cruise_speed_mps,
            straight_boost_mps=controller.cfg.straight_boost_mps,
        )

    def compute(
        self,
        perception: LanePerception,
        current_speed_mps: float,
        dt: float = 1.0 / 30.0,
    ) -> AdaptiveControlCommand:
        ctrl_cmd = self._controller.compute(
            perception, current_speed_mps=current_speed_mps, dt=dt
        )

        path_estimate = self._path_planner.update(perception)

        speed_decision = None
        if self._enable_predictive_speed:
            speed_decision = self._speed_planner.compute(
                current_speed_mps=current_speed_mps,
                path_estimate=path_estimate,
                perception=perception,
                dt=dt,
            )

        final_target_speed = ctrl_cmd.target_speed_mps
        planner_active = False
        planner_speed_cap = None
        planner_reason = ctrl_cmd.mode
        planner_confidence = 0.0
        planner_fallback = ""
        path_uncertainty = path_estimate.path_uncertainty
        metric_valid = path_estimate.metric_valid

        if speed_decision is not None and speed_decision.planner_active:
            planner_active = True
            planner_speed_cap = speed_decision.target_speed_mps
            planner_reason = speed_decision.reason
            planner_confidence = speed_decision.confidence
            planner_fallback = speed_decision.fallback_reason
            final_target_speed = min(ctrl_cmd.target_speed_mps, speed_decision.target_speed_mps)
        elif speed_decision is not None:
            planner_active = False
            planner_fallback = speed_decision.fallback_reason or "planner_inactive"

        if final_target_speed <= 1e-4:
            throttle = 0.0
            brake = 1.0
        else:
            err = final_target_speed - current_speed_mps
            cfg = self._controller.cfg
            if err >= -0.02:
                throttle = max(0.0, min(cfg.max_throttle, cfg.speed_kp * err + 0.14))
                brake = 0.0
            else:
                throttle = 0.0
                brake = max(0.0, min(1.0, cfg.brake_kp * (-err)))

        if speed_decision is not None and speed_decision.brake_recommended:
            brake = max(brake, 0.5)

        steer = max(-1.0, min(1.0, ctrl_cmd.steer))
        throttle = max(0.0, min(1.0, throttle))
        brake = max(0.0, min(1.0, brake))
        final_target_speed = max(0.0, min(final_target_speed, 2.5))

        final_mode = ctrl_cmd.mode
        if planner_active:
            if speed_decision is not None and speed_decision.brake_recommended:
                final_mode = f"{ctrl_cmd.mode}|PREDICTIVE_BRAKE"
            else:
                final_mode = f"{ctrl_cmd.mode}|PREDICTIVE_{speed_decision.reason.upper()}"
        elif planner_fallback:
            final_mode = f"{ctrl_cmd.mode}|FALLBACK_{planner_fallback.upper()}"

        return AdaptiveControlCommand(
            steer=steer,
            throttle=throttle,
            brake=brake,
            target_speed_mps=final_target_speed,
            mode=final_mode,
            planner_active=planner_active,
            planner_speed_cap_mps=planner_speed_cap,
            planner_reason=planner_reason,
            planner_confidence=planner_confidence,
            planner_fallback_reason=planner_fallback,
            path_uncertainty=path_uncertainty,
            metric_valid=metric_valid,
        )

    def reset(self) -> None:
        self._controller.reset()
        self._path_planner = LocalPathPlanner(
            calibration_provider=self._calibration_provider,
            image_width_px=self._image_w,
            image_height_px=self._image_h,
        )
        self._speed_planner = AdaptiveSpeedPlanner(
            wheelbase_m=self._controller.cfg.wheelbase_m,
            max_steer_rad=self._controller.cfg.max_steer_rad,
            max_accel_mps2=self._controller.cfg.max_accel_mps2,
            max_decel_mps2=self._controller.cfg.max_decel_mps2,
            min_corner_speed_mps=self._controller.cfg.min_corner_speed_mps,
            cruise_speed_mps=self._controller.cfg.cruise_speed_mps,
            straight_boost_mps=self._controller.cfg.straight_boost_mps,
        )