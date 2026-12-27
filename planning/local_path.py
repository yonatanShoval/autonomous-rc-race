"""Local path understanding for online track adaptation.

Estimates visible path geometry from camera-derived perception data,
without track identity, track maps, or simulator ground truth.

Does NOT perform track-element classification (Hairpin, Omega, Chicane,
etc.). Responds to measured geometric properties only, working with any
track shape.

Metric curvature convention:
- Curvature kappa > 0 means a LEFT turn (consistent with perception.interfaces.LanePerception)
- When metric calibration is valid: kappa is in 1/meters, computed from
  vehicle-local metric coordinates (x_fwd, y_left) projected through the
  camera homography.
- When calibration is invalid: curvature is a dimensionless image-space
  proxy and must NOT be used in physical cornering equations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from perception.interfaces import LanePerception
from planning.calibration import CameraCalibration


@dataclass
class LocalPathEstimate:
    """Estimated geometry of the visible path ahead.

    All curvature values are signed (positive = left turn). When metric
    calibration is valid, curvature is in 1/meters and distances in
    meters. When calibration is unavailable, curvature is a dimensionless
    image-space proxy and distances are None.

    curvature_at_lookahead_px retains the raw image-space curvature proxy
    for diagnostics only; it is never used in physical equations.
    """

    curvature_at_lookahead: float = 0.0
    curvature_ahead: list[float] = field(default_factory=list)
    distance_to_tighter_curve_m: Optional[float] = None
    lookahead_distance_m: Optional[float] = None
    curvature_at_lookahead_px: float = 0.0
    lookahead_pt_px: Optional[tuple[int, int]] = None
    path_confidence: float = 0.0
    path_uncertainty: float = 1.0
    metric_valid: bool = False
    calibration_confidence: float = 0.0
    projection_valid: bool = False
    projection_degenerate: bool = False
    perception_status: str = ""
    perception_confidence: float = 0.0
    perception_uncertainty: float = 1.0

    @property
    def max_curvature_ahead(self) -> float:
        if not self.curvature_ahead:
            return abs(self.curvature_at_lookahead)
        return max(abs(self.curvature_at_lookahead), max(abs(c) for c in self.curvature_ahead))

    @property
    def effective_lookahead_m(self) -> Optional[float]:
        return self.lookahead_distance_m if self.metric_valid else None

    @property
    def safe_curvature_1pm(self) -> float:
        """Return curvature in 1/meters if metric calibration is valid,
        else 0.0 (conservative: assume straight when physical curvature
        cannot be computed)."""
        if self.metric_valid and self.projection_valid and not self.projection_degenerate:
            return self.curvature_at_lookahead
        return 0.0


class LocalPathPlanner:
    """Estimates local path geometry from camera perception.

    Uses ONLY LanePerception output + camera calibration. Never accesses
    simulator ground truth, track centerline, or future path coordinates.
    """

    def __init__(
        self,
        calibration_provider,
        image_width_px: int = 848,
        image_height_px: int = 478,
        min_path_points: int = 4,
        curvature_sample_fractions: tuple[float, ...] = (0.25, 0.50, 0.75, 1.0),
    ) -> None:
        self._calibration_provider = calibration_provider
        self._image_w = image_width_px
        self._image_h = image_height_px
        self._min_path_points = min_path_points
        self._curvature_sample_fractions = curvature_sample_fractions

    @property
    def image_width_px(self) -> int:
        return self._image_w

    @property
    def image_height_px(self) -> int:
        return self._image_h

    def update(self, perception: LanePerception) -> LocalPathEstimate:
        cal = self._calibration_provider.get_calibration()

        est = LocalPathEstimate(
            perception_status=perception.status,
            perception_confidence=perception.confidence,
            perception_uncertainty=perception.uncertainty,
            metric_valid=cal.is_valid,
            calibration_confidence=cal.confidence,
        )

        if not perception.valid or len(perception.path_points_px) < self._min_path_points:
            est.path_confidence = 0.0
            est.path_uncertainty = 1.0
            est.curvature_at_lookahead = 0.0
            est.curvature_at_lookahead_px = 0.0
            est.lookahead_pt_px = perception.lookahead_pt
            est.lookahead_distance_m = None
            est.projection_valid = False
            est.projection_degenerate = True
            return est

        path_px = perception.path_points_px
        if perception.lookahead_pt is not None:
            est.lookahead_pt_px = perception.lookahead_pt

        # --- Image-space curvature proxy (diagnostics only, never used in physics) ---
        curvature_proxy_values = self._compute_path_curvature(path_px)
        est.curvature_at_lookahead_px = (
            curvature_proxy_values[-1] if curvature_proxy_values else 0.0
        )

        # --- Metric-space curvature (physical, 1/meters) when calibration valid ---
        metric_curvature_values = []
        projection_valid = False
        projection_degenerate = True

        if cal.is_valid and cal.homography_px_to_vehicle_m is not None:
            metric_pts = self._project_path_to_meters(path_px, cal)
            metric_pts_valid = [p for p in metric_pts if p is not None]
            if len(metric_pts_valid) >= self._min_path_points:
                projection_valid = True
                xs = [p[0] for p in metric_pts_valid]
                ys = [p[1] for p in metric_pts_valid]
                x_span = max(xs) - min(xs)
                y_span = max(ys) - min(ys)
                # Degenerate = cannot compute curvature (all points at same
                # forward distance). A straight path (y_span == 0) is valid.
                if x_span > 1e-4:
                    projection_degenerate = False
                    metric_curvature_values = self._compute_metric_curvature(
                        metric_pts_valid, cal
                    )
                else:
                    # Degenerate projection: all points at same forward distance.
                    # Cannot compute curvature; assume straight (kappa = 0).
                    # This is still a valid physical estimate (straight path).
                    metric_curvature_values = [0.0] * len(
                        self._curvature_sample_fractions
                    )

        est.projection_valid = projection_valid
        est.projection_degenerate = projection_degenerate

        # Choose curvature source: metric (physical) when valid and non-degenerate,
        # otherwise image-space proxy flagged as non-physical.
        if metric_curvature_values:
            est.curvature_ahead = metric_curvature_values
            est.curvature_at_lookahead = metric_curvature_values[-1]
        elif curvature_proxy_values:
            est.curvature_ahead = curvature_proxy_values
            est.curvature_at_lookahead = curvature_proxy_values[-1]

        metric_pts_for_dist = (
            self._project_path_to_meters(path_px, cal) if cal.is_valid else None
        )
        est.distance_to_tighter_curve_m = self._distance_to_tighter_curve(
            path_px, est.curvature_ahead, cal, metric_pts_for_dist
        )

        est.lookahead_distance_m = self._compute_lookahead_distance(perception, cal)

        est.path_confidence, est.path_uncertainty = self._compute_path_confidence(
            perception, cal, est.curvature_ahead, projection_valid, projection_degenerate
        )

        return est

    def _compute_path_curvature(self, path_px: list[tuple[int, int]]) -> list[float]:
        """Compute dimensionless image-space curvature proxy (diagnostics only).

        This value is NOT physical curvature and must never be used in
        cornering equations. It is retained for diagnostics and fallback
        behavior when metric calibration is unavailable.
        """
        if len(path_px) < 3:
            return []

        pts = np.array(path_px, dtype=np.float64)
        xs = pts[:, 0]
        ys = pts[:, 1]

        yn = (ys - ys.min()) / max(1.0, (ys.max() - ys.min()))
        if (yn.max() - yn.min()) < 0.1:
            return []

        try:
            coeffs = np.polyfit(yn, xs, deg=2)
        except (np.linalg.LinAlgError, ValueError):
            return []

        curvature_proxy = -(2.0 * coeffs[0]) / max(1.0, float(self._image_w))

        return [curvature_proxy] * len(self._curvature_sample_fractions)

    def _project_path_to_meters(
        self,
        path_px: list[tuple[int, int]],
        cal: CameraCalibration,
    ) -> list[Optional[tuple[float, float]]]:
        """Project image-space path points into vehicle-local metric coordinates.

        Returns None for any point that cannot be projected (invalid
        homography, division by zero, etc.). Caller filters out None values.
        """
        if not cal.is_valid or cal.homography_px_to_vehicle_m is None:
            return [None] * len(path_px)
        return cal.pixels_to_vehicle_m([(float(u), float(v)) for u, v in path_px])

    def _compute_metric_curvature(
        self,
        metric_pts: list[tuple[float, float]],
        cal: CameraCalibration,
    ) -> list[float]:
        """Compute physical curvature in 1/meters from vehicle-local metric points.

        Fits y_left = a * x_fwd^2 + b * x_fwd + c where:
          - x_fwd is forward distance in meters
          - y_left is lateral offset in meters (+ = left)

        Curvature kappa = 2a / (1 + (2ax + b)^2)^(3/2), evaluated at the
        lookahead point. kappa > 0 means LEFT turn (consistent with
        LanePerception.sign convention).

        We sample curvature at multiple x_fwd positions along the visible
        path to get curvature_ahead (for predictive braking).
        """
        if len(metric_pts) < 3:
            return []

        pts = np.array(metric_pts, dtype=np.float64)
        xs = pts[:, 0]  # forward distance
        ys = pts[:, 1]  # lateral offset

        # Sort by forward distance for stable fitting
        order = np.argsort(xs)
        xs = xs[order]
        ys = ys[order]

        x_span = xs.max() - xs.min()
        if x_span < 1e-4:
            return []

        # Normalize x for numerical stability in polyfit
        x_norm = (xs - xs.min()) / x_span

        # Fit y = a*x^2 + b*x + c in normalized coordinates
        try:
            coeffs = np.polyfit(x_norm, ys, deg=2)
        except (np.linalg.LinAlgError, ValueError):
            return []

        # coeffs[0] = a (x_norm^2), coeffs[1] = b (x_norm), coeffs[2] = c
        # Convert back to original x coordinates:
        # y = a * ((x - x_min)/x_span)^2 + b * ((x - x_min)/x_span) + c
        #   = (a/x_span^2) * x^2 + (-2*a*x_min/x_span^2 + b/x_span) * x + ...
        a_norm = coeffs[0]
        b_norm = coeffs[1]
        x_min = xs.min()

        # d^2y/dx^2 = 2*a_norm / x_span^2
        d2y_dx2 = 2.0 * a_norm / (x_span * x_span)
        # dy/dx = 2*a_norm*((x-x_min)/x_span)/x_span + b_norm/x_span
        #        = (2*a_norm*(x-x_min) + b_norm*x_span) / x_span^2

        curvatures = []
        for frac in self._curvature_sample_fractions:
            # Sample at fraction along the forward span
            x_s = x_min + frac * x_span
            dy_dx = (2.0 * a_norm * (x_s - x_min) + b_norm * x_span) / (x_span * x_span)
            # kappa = y'' / (1 + y'^2)^(3/2)
            kappa = d2y_dx2 / (1.0 + dy_dx * dy_dx) ** 1.5
            curvatures.append(float(kappa))

        return curvatures

    def _distance_to_tighter_curve(
        self,
        path_px: list[tuple[int, int]],
        curvature_values: list[float],
        cal: CameraCalibration,
        metric_pts: Optional[list[Optional[tuple[float, float]]]] = None,
    ) -> Optional[float]:
        """Distance to a tighter curve ahead, in meters.

        Uses metric-space projection when available and valid; otherwise
        returns None (cannot claim physical distance without calibration).
        """
        if len(curvature_values) < 2:
            return None

        base_curv = abs(curvature_values[0])
        for i, curv in enumerate(curvature_values[1:], start=1):
            if abs(curv) > base_curv * 1.5 + 0.05:
                idx = min(i * len(path_px) // len(curvature_values), len(path_px) - 1)
                u, v = path_px[idx]
                if (
                    cal.is_valid
                    and cal.homography_px_to_vehicle_m is not None
                    and metric_pts is not None
                    and idx < len(metric_pts)
                    and metric_pts[idx] is not None
                ):
                    x_fwd, _ = metric_pts[idx]
                    return max(0.0, x_fwd)
                return None

        return None

    def _compute_lookahead_distance(
        self, perception: LanePerception, cal: CameraCalibration
    ) -> Optional[float]:
        if not cal.is_valid or perception.lookahead_pt is None:
            return None

        u, v = perception.lookahead_pt
        result = cal.pixel_to_vehicle_m(float(u), float(v))
        if result is None:
            return None
        x_fwd, _ = result
        return max(0.0, x_fwd)

    def _compute_path_confidence(
        self,
        perception: LanePerception,
        cal: CameraCalibration,
        curvature_values: list[float],
        projection_valid: bool = False,
        projection_degenerate: bool = True,
    ) -> tuple[float, float]:
        base_conf = perception.confidence

        status = perception.status
        if status in ("LEFT_ONLY", "RIGHT_ONLY"):
            base_conf *= 0.75
        elif status == "DASHED_ONLY":
            base_conf *= 0.55
        elif status == "LOST":
            base_conf = 0.0

        stability = max(0.0, min(1.0, perception.temporal_stability))
        base_conf *= 0.7 + 0.3 * stability

        base_conf *= (1.0 - 0.5 * perception.uncertainty)

        if not cal.is_valid:
            base_conf *= 0.6

        # Penalize when metric projection is entirely invalid (can't project
        # any points). A degenerate projection (straight path, zero curvature)
        # is still valid and should not be penalized.
        if cal.is_valid and not projection_valid:
            base_conf *= 0.5

        if len(curvature_values) >= 2:
            curv_spread = max(abs(c) for c in curvature_values) - min(
                abs(c) for c in curvature_values
            )
            base_conf *= max(0.5, 1.0 - curv_spread)

        confidence = float(max(0.0, min(1.0, base_conf)))
        uncertainty = float(max(0.0, min(1.0, 1.0 - confidence)))

        return confidence, uncertainty