"""Camera calibration interface for online track adaptation.

Provides a portable abstraction for interpreting image geometry in
vehicle-relative physical coordinates. Supports simulation calibration,
future physical-camera calibration, and explicit validity/confidence.

Never assumes that an arbitrary pixel-to-meter transformation is valid.
When metric calibration is unavailable or invalid, consumers must use
only defensible image-space information with conservative behavior.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CameraCalibration:
    """Result of camera calibration: pixel -> vehicle-local meter mapping.

    Attributes:
        is_valid: Whether the calibration is trustworthy for metric conversion.
        confidence: Confidence in the calibration [0.0, 1.0].
        homography_px_to_vehicle_m: 3x3 homography mapping image (u, v, 1) ->
            vehicle-local (x_fwd, y_left, 1) in meters. None if not available.
        source: Calibration source identifier ("sim", "physical", "none").
        note: Human-readable note about calibration provenance/limitations.
    """

    is_valid: bool = False
    confidence: float = 0.0
    homography_px_to_vehicle_m: Optional[np.ndarray] = None
    source: str = "none"
    note: str = ""

    def pixel_to_vehicle_m(self, u: float, v: float) -> Optional[tuple[float, float]]:
        """Convert a single image pixel (u, v) to vehicle-local meters (x_fwd, y_left).

        Returns None if calibration is invalid or homography unavailable.
        """
        if not self.is_valid or self.homography_px_to_vehicle_m is None:
            return None
        H = self.homography_px_to_vehicle_m
        p = np.array([u, v, 1.0], dtype=np.float64)
        q = H @ p
        if abs(q[2]) < 1e-9:
            return None
        return float(q[0] / q[2]), float(q[1] / q[2])

    def pixels_to_vehicle_m(
        self, points_px: list[tuple[float, float]]
    ) -> list[Optional[tuple[float, float]]]:
        """Convert multiple image pixels to vehicle-local meters."""
        return [self.pixel_to_vehicle_m(u, v) for u, v in points_px]


class CalibrationProvider(ABC):
    """Abstract provider of camera calibration.

    Implementations:
    - SimCalibrationProvider: wraps SimCameraSource homography.
    - PhysicalCalibrationProvider (future): wraps physical camera calibration.
    - NoCalibrationProvider: always returns invalid calibration.
    """

    @abstractmethod
    def get_calibration(self) -> CameraCalibration:
        """Return current camera calibration."""

    @abstractmethod
    def source_name(self) -> str:
        """Return human-readable provider identifier."""


class SimCalibrationProvider(CalibrationProvider):
    """Simulation calibration provider wrapping SimCameraSource.

    Uses SimCameraSource.get_ground_homography_px_to_vehicle_m() which
    depends ONLY on camera intrinsics/extrinsics (NOT on vehicle world
    position or track ground truth). Mirrors calibrating a real fixed FPV
    camera on the RC car once.
    """

    def __init__(self, camera_source) -> None:
        self._camera = camera_source

    def get_calibration(self) -> CameraCalibration:
        try:
            H = self._camera.get_ground_homography_px_to_vehicle_m()
            if H is None or H.shape != (3, 3):
                return CameraCalibration(
                    is_valid=False,
                    confidence=0.0,
                    source="sim",
                    note="Homography unavailable or wrong shape",
                )
            return CameraCalibration(
                is_valid=True,
                confidence=1.0,
                homography_px_to_vehicle_m=H,
                source="sim",
                note=(
                    "Simulated camera homography from uncalibrated estimates. "
                    "Metric distances are simulator-consistent, not physically measured."
                ),
            )
        except Exception:
            return CameraCalibration(
                is_valid=False,
                confidence=0.0,
                source="sim",
                note="Homography computation failed",
            )

    def source_name(self) -> str:
        return "sim"


class NoCalibrationProvider(CalibrationProvider):
    """Placeholder provider returning invalid calibration.

    Used when no camera calibration is available. Consumers must fall back
    to image-space information with conservative behavior.
    """

    def get_calibration(self) -> CameraCalibration:
        return CameraCalibration(
            is_valid=False,
            confidence=0.0,
            source="none",
            note="No calibration provider configured",
        )

    def source_name(self) -> str:
        return "none"