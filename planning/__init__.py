"""Online track adaptation planning package.

Provides local path understanding, predictive adaptive speed planning,
and integration with the existing steering controller for closed-loop
online track adaptation without track-specific logic or ground truth.
"""

from .calibration import (
    CameraCalibration,
    CalibrationProvider,
    NoCalibrationProvider,
    SimCalibrationProvider,
)
from .local_path import LocalPathEstimate, LocalPathPlanner
from .speed_planner import AdaptiveSpeedPlanner, SpeedDecision
from .adaptive_planner import AdaptiveControlCommand, AdaptivePlanner

__all__ = [
    "CameraCalibration",
    "CalibrationProvider",
    "NoCalibrationProvider",
    "SimCalibrationProvider",
    "LocalPathEstimate",
    "LocalPathPlanner",
    "AdaptiveSpeedPlanner",
    "SpeedDecision",
    "AdaptiveControlCommand",
    "AdaptivePlanner",
]