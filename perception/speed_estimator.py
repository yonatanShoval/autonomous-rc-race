"""Visual speed estimation from consecutive camera frames using lane features.

Estimates vehicle forward speed by tracking lane boundary/center points across
consecutive frames. Uses camera homography (pixel -> vehicle-local meters) when
available for metric speed estimation. Falls back to image-space relative speed
when calibration is unavailable, clearly marked as relative_only.

Never presents uncalibrated estimates as measured physical speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict

import math
import cv2
import numpy as np

from perception.interfaces import LanePerception
from planning.calibration import CameraCalibration, CalibrationProvider


@dataclass
class SpeedEstimate:
    """Result of visual speed estimation.

    Attributes:
        speed_mps: Estimated forward speed. In m/s when calibration_valid=True,
            otherwise in relative units (0.0 to ~1.0+).
        yaw_rate_rad_s: Estimated yaw rate. In rad/s when calibration_valid=True,
            otherwise in relative units.
        confidence: Confidence in the estimate [0.0, 1.0].
        calibration_valid: Whether metric calibration is available.
        relative_only: True if speed/yaw are relative (no calibration).
        frames_tracked: Number of consecutive valid frames tracked.
    """

    speed_mps: float = 0.0
    yaw_rate_rad_s: float = 0.0
    confidence: float = 0.0
    calibration_valid: bool = False
    relative_only: bool = True
    frames_tracked: int = 0


class VisualSpeedEstimator:
    """Estimate vehicle forward speed from consecutive camera frames."""

    def __init__(
        self,
        calibration_provider: Optional[CalibrationProvider] = None,
        fps: float = 30.0,
        ema_alpha: float = 0.6,
        min_points: int = 4,
        max_speed_mps: float = 2.5,
        lateral_tol_m: float = 0.08,
        min_dx_m: float = 0.005,
        min_shift_px: float = 2.0,
        max_accel_mps2: float = 3.0,
        max_dx_m: float = 0.10,
        max_match_dist_m: float = 0.15,
        flow_scale: float = 1.0,       # optical flow resolution scale (1.0 = full res, 0.5 = half res)
    ) -> None:
        self._calibration_provider = calibration_provider
        self._fps = float(fps)
        self._ema_alpha = float(ema_alpha)
        self._min_points = int(min_points)
        self._max_speed_mps = float(max_speed_mps)
        self._lateral_tol_m = float(lateral_tol_m)
        # Minimum forward displacement (m, metric mode) below which motion is
        # treated as zero — prevents detection jitter from being reported as
        # spurious forward speed when the vehicle is stationary.
        self._min_dx_m = float(min_dx_m)
        # Minimum vertical pixel shift (image-space mode) below which motion is
        # treated as zero.
        self._min_shift_px = float(min_shift_px)
        # Maximum rate of change of the EMA speed estimate (m/s^2). Prevents the
        # estimate from jumping from 0 to max_speed in a few frames due to a
        # single spurious detection.
        self._max_accel_mps2 = float(max_accel_mps2)
        # Maximum forward displacement between consecutive frames for a valid
        # feature match. Features that appear to move farther than this in one
        # frame are rejected as mismatches (e.g. homography amplification of
        # detection jitter at a standstill).
        self._max_dx_m = float(max_dx_m)
        # Maximum 2D distance (m) for accepting a feature match between frames.
        # Points farther apart than this are rejected as mismatches rather than
        # treated as motion, preventing lateral-ambiguity matches from creating
        # false forward speed.
        self._max_match_dist_m = float(max_match_dist_m)
        self._flow_scale = float(flow_scale)

        # Camera parameters for optical flow projection (from calibration)
        self._camera_fy: Optional[float] = None
        self._camera_cx: Optional[float] = None
        self._camera_cy: Optional[float] = None
        self._camera_height_m: Optional[float] = None
        self._camera_pitch_rad: Optional[float] = None

        self._prev_path_px: Optional[list[tuple[int, int]]] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_timestamp: Optional[float] = None
        self._prev_speed_ema: float = 0.0
        self._speed_ema: float = 0.0
        self._yaw_rate_ema: float = 0.0
        self._frames_tracked: int = 0

    def update(
        self,
        perception: LanePerception,
        timestamp_seconds: float,
        dt: float,
        gray_image: Optional[np.ndarray] = None,
    ) -> SpeedEstimate:
        cal: Optional[CameraCalibration] = None
        if self._calibration_provider is not None:
            try:
                cal = self._calibration_provider.get_calibration()
            except Exception:
                cal = None

        path_px: Optional[list[tuple[int, int]]] = None
        if (
            perception.valid
            and perception.path_points_px
            and len(perception.path_points_px) >= self._min_points
        ):
            path_px = perception.path_points_px

        dt_safe = max(dt, 1e-4)

        if path_px is None:
            self._speed_ema *= 0.85
            self._yaw_rate_ema *= 0.85
            self._prev_path_px = None
            self._prev_timestamp = timestamp_seconds
            self._frames_tracked = max(0, self._frames_tracked - 1)
            cal_valid = cal is not None and cal.is_valid
            return SpeedEstimate(
                speed_mps=self._speed_ema,
                yaw_rate_rad_s=self._yaw_rate_ema,
                confidence=0.0,
                calibration_valid=cal_valid,
                relative_only=not cal_valid,
                frames_tracked=self._frames_tracked,
            )

        # Compute grayscale frame for optical flow
        curr_gray: Optional[np.ndarray] = gray_image

        speed_mps = 0.0
        yaw_rate = 0.0
        has_motion = False

        if self._prev_path_px is not None and self._prev_timestamp is not None:
            # Primary: optical flow speed estimation (handles large displacements)
            of_speed = 0.0
            of_yaw = 0.0
            if (curr_gray is not None and self._prev_gray is not None
                    and cal is not None and cal.is_valid):
                H = cal.homography_px_to_vehicle_m
                if H is not None:
                    of_speed, of_yaw, of_valid = self._compute_optical_flow_speed(
                        self._prev_gray, curr_gray, dt_safe, H
                    )

            # Only accept optical flow if it detects meaningful motion.
            # Near-zero flow (below min_dx threshold) is treated as no motion
            # so the feature-based fallback can run.
            if of_valid and abs(of_speed) > self._min_dx_m / dt_safe:
                speed_mps = of_speed
                yaw_rate = of_yaw
                has_motion = True

            # Fallback: feature-based speed estimation
            if not has_motion:
                speed_mps, yaw_rate, has_matches = self._compute_motion(
                    self._prev_path_px, path_px, dt_safe, cal
                )
                if has_matches:
                    has_motion = True

            # Only update the EMA when valid motion data was found.
            if has_motion:
                self._speed_ema = self._ema_alpha * speed_mps + (1.0 - self._ema_alpha) * self._speed_ema
                self._yaw_rate_ema = (
                    self._ema_alpha * yaw_rate + (1.0 - self._ema_alpha) * self._yaw_rate_ema
                )

        # Store grayscale frame for next iteration
        if curr_gray is not None:
            self._prev_gray = curr_gray

        # Acceleration limiting: the EMA estimate cannot change faster than
        # max_accel_mps2 * dt. Prevents a single spurious detection from
        # jumping the estimate from 0 to max_speed in a few frames, which
        # would cause the controller to brake unnecessarily.
        max_delta = self._max_accel_mps2 * dt_safe
        speed_change = self._speed_ema - self._prev_speed_ema
        if abs(speed_change) > max_delta:
            self._speed_ema = self._prev_speed_ema + max_delta * (
                1.0 if speed_change > 0 else -1.0
            )
        self._prev_speed_ema = self._speed_ema

        self._speed_ema = max(0.0, min(self._max_speed_mps, self._speed_ema))

        self._prev_path_px = path_px
        self._prev_timestamp = timestamp_seconds
        self._frames_tracked += 1

        cal_valid = cal is not None and cal.is_valid
        conf_tracking = min(1.0, self._frames_tracked / 8.0)
        conf_perception = max(0.0, min(1.0, perception.confidence))
        confidence = conf_tracking * conf_perception
        if not cal_valid:
            confidence *= 0.5

        return SpeedEstimate(
            speed_mps=self._speed_ema,
            yaw_rate_rad_s=self._yaw_rate_ema,
            confidence=confidence,
            calibration_valid=cal_valid,
            relative_only=not cal_valid,
            frames_tracked=self._frames_tracked,
        )

    def reset(self) -> None:
        self._prev_path_px = None
        self._prev_timestamp = None
        self._prev_gray = None
        self._prev_speed_ema = 0.0
        self._speed_ema = 0.0
        self._yaw_rate_ema = 0.0
        self._frames_tracked = 0

    # ------------------------------------------------------------------
    # Internal: motion computation
    # ------------------------------------------------------------------

    def _compute_motion(
        self,
        prev_path_px: list[tuple[int, int]],
        curr_path_px: list[tuple[int, int]],
        dt: float,
        cal: Optional[CameraCalibration],
    ) -> tuple[float, float]:
        cal_valid = (
            cal is not None
            and cal.is_valid
            and cal.homography_px_to_vehicle_m is not None
        )
        if cal_valid:
            return self._compute_metric_motion(prev_path_px, curr_path_px, dt, cal)
        return self._compute_image_space_motion(
            prev_path_px, curr_path_px, dt, H
        )

    def _compute_optical_flow_speed(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        dt: float,
        H: np.ndarray,
    ) -> tuple[float, float, bool]:
        """Estimate forward speed using dense optical flow.

        Computes dense optical flow between consecutive grayscale frames and
        projects the flow vectors through the homography to estimate forward
        motion in meters per second. This handles large pixel displacements
        that feature-based tracking cannot handle at the camera's low mounting
        height.
        """
        h, w = curr_gray.shape

        # Optionally downscale for faster optical flow computation.
        # Displacement vectors are scaled back up afterward.
        if self._flow_scale < 1.0:
            small_h = max(1, int(round(h * self._flow_scale)))
            small_w = max(1, int(round(w * self._flow_scale)))
            prev_small = cv2.resize(prev_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
            curr_small = cv2.resize(curr_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        else:
            prev_small = prev_gray
            curr_small = curr_gray

        try:
            flow_small = cv2.calcOpticalFlowFarneback(
                prev_small, curr_small, None,
                pyr_scale=0.5, levels=3, winsize=15, iterations=3,
                poly_n=5, poly_sigma=1.2, flags=0,
            )
        except cv2.error:
            return 0.0, 0.0, False

        # Upscale flow vectors back to original resolution.
        # Flow in downscaled image is scaled by flow_scale, so divide to recover.
        if self._flow_scale < 1.0:
            flow = cv2.resize(
                flow_small, (w, h), interpolation=cv2.INTER_LINEAR
            ) / self._flow_scale
        else:
            flow = flow_small

        # Coordinate grids
        u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))
        u_flat = u_coords.flatten().astype(np.float64)
        v_flat = v_coords.flatten().astype(np.float64)

        # Flow components (pixel displacement from prev to curr frame)
        fu = flow[..., 0].flatten().astype(np.float64)
        fv = flow[..., 1].flatten().astype(np.float64)

        # Valid mask: lane region (below horizon), reasonable flow magnitude
        horizon_y = int(h * 0.50)
        lane_mask = (v_flat > horizon_y) & (v_flat < h - 5)
        flow_mask = (np.abs(fu) < 60) & (np.abs(fv) < 60)
        valid = lane_mask & flow_mask

        if not np.any(valid):
            return 0.0, 0.0, False

        u_v = u_flat[valid]
        v_v = v_flat[valid]
        fu_v = fu[valid]
        fv_v = fv[valid]

        # Project original pixels to metric via homography
        p1 = np.stack([u_v, v_v, np.ones_like(u_v)], axis=1).T  # 3xN
        q1 = H @ p1
        q1 = q1 / q1[2:3, :]
        x1 = q1[0, :]  # forward distance

        # Project flow-displaced pixels to metric
        u2 = u_v + fu_v
        v2 = v_v + fv_v
        valid2 = (u2 >= 0) & (u2 < w) & (v2 >= 0) & (v2 < h)

        if not np.any(valid2):
            return 0.0, 0.0, False

        u2_v = u2[valid2]
        v2_v = v2[valid2]
        p2 = np.stack([u2_v, v2_v, np.ones_like(u2_v)], axis=1).T
        q2 = H @ p2
        q2 = q2 / q2[2:3, :]
        x2 = q2[0, :]

        # Forward displacement: x1 - x2 (positive = feature got closer)
        # x2 is already computed from valid2 subset, so index x1 with valid2
        dx = x1[valid2] - x2

        # Filter outliers
        dx = dx[np.abs(dx) < 0.5]

        if len(dx) == 0:
            return 0.0, 0.0, False

        # Use 85th percentile instead of median: closer pixels (bottom of
        # image) move more per meter of forward motion, so they appear at
        # the higher end of the displacement distribution. This weights
        # near-field features more heavily where the flow signal is stronger.
        # Use 95th percentile: near-field pixels (bottom of image) move the
        # most per meter of forward motion, so they appear at the top of the
        # displacement distribution. This gives the strongest motion signal.
        pct_dx = float(np.percentile(dx, 95))
        speed = pct_dx / dt

        # Yaw rate from differential vertical flow (left vs right)
        mid_w = w / 2.0
        left_mask = valid & (u_flat < mid_w)
        right_mask = valid & (u_flat >= mid_w)
        yaw_rate = 0.0
        if np.any(left_mask) and np.any(right_mask):
            left_vf = float(np.median(fv[left_mask]))
            right_vf = float(np.median(fv[right_mask]))
            yaw_rate = (right_vf - left_vf) / (w * dt)
            yaw_rate = max(-5.0, min(5.0, yaw_rate))

        return max(0.0, speed), yaw_rate, True

    def _compute_metric_motion(
        self,
        prev_path_px: list[tuple[int, int]],
        curr_path_px: list[tuple[int, int]],
        dt: float,
        cal: CameraCalibration,
    ) -> tuple[float, float]:
        H = cal.homography_px_to_vehicle_m

        curr_metric = [p for p in self._project_points(curr_path_px, H) if p is not None]
        prev_metric = [p for p in self._project_points(prev_path_px, H) if p is not None]

        if len(curr_metric) < 3 or len(prev_metric) < 3:
            return 0.0, 0.0

        curr_metric.sort(key=lambda p: p[0])
        prev_metric.sort(key=lambda p: p[0])

        speeds: list[float] = []
        for x_curr, y_curr in curr_metric:
            # Match each current point to the previous point at the SAME lateral
            # position (y) but different forward distance (x). When the vehicle
            # moves forward by dx, a feature at lateral position y shifts from
            # x_prev = x_curr + dx to x_curr. Matching by lateral position
            # avoids the 2D nearest-neighbor ambiguity where points from
            # different forward distances can be close in 2D space on curves.
            lateral_candidates = [
                (x_p, y_p) for x_p, y_p in prev_metric
                if abs(y_p - y_curr) < self._lateral_tol_m
            ]
            if not lateral_candidates:
                continue

            # Among lateral candidates, pick the one with forward distance
            # closest to x_curr (smallest |dx|). This pairs the same physical
            # feature across frames.
            x_prev, y_prev = min(
                lateral_candidates,
                key=lambda c: abs(c[0] - x_curr),
            )

            dx = x_curr - x_prev
            # Reject feature matches that moved too far forward in one
            # frame — indicates a mismatched feature pair or homography
            # amplification of detection jitter at a standstill.
            if abs(dx) > self._max_dx_m:
                continue
            # Ignore sub-threshold displacement — detection jitter at a
            # standstill must not be reported as forward motion.
            if abs(dx) < self._min_dx_m:
                continue
            speed_candidate = -dx / dt

            if 0.0 <= speed_candidate <= self._max_speed_mps * 2.0:
                speeds.append(speed_candidate)

        if not speeds:
            return 0.0, 0.0, False

        speed_mps = float(np.median(speeds))
        yaw_rate = self._estimate_yaw_rate(curr_metric, prev_metric, dt)

        return speed_mps, yaw_rate, True

    def _compute_image_space_motion(
        self,
        prev_path_px: list[tuple[int, int]],
        curr_path_px: list[tuple[int, int]],
        dt: float,
        H: Optional[np.ndarray] = None,
    ) -> tuple[float, float, bool]:
        if len(curr_path_px) < 3 or len(prev_path_px) < 3:
            return 0.0, 0.0, False

        def center_by_row(points: list[tuple[int, int]]) -> dict[int, float]:
            by_row: dict[int, list[float]] = {}
            for u, v in points:
                vi = int(v)
                by_row.setdefault(vi, []).append(float(u))
            return {v: float(np.median(xs)) for v, xs in by_row.items()}

        curr_by_row = center_by_row(curr_path_px)
        prev_by_row = center_by_row(prev_path_px)

        shifts: list[float] = []
        for v_curr, x_curr in curr_by_row.items():
            best_v: Optional[int] = None
            best_diff = float("inf")
            for v_prev, x_prev in prev_by_row.items():
                diff = abs(x_prev - x_curr)
                if diff < best_diff:
                    best_diff = diff
                    best_v = v_prev

            if best_v is not None and best_diff < 12.0 and best_v < v_curr:
                shift = float(v_curr - best_v)
                # Ignore sub-threshold pixel shifts — detection jitter at a
                # standstill must not be reported as forward motion.
                if abs(shift) < self._min_shift_px:
                    continue
                shifts.append(shift)

        if not shifts:
            # No forward motion detected, but yaw may still be present from
            # lateral lane-center shift at a reference row.
            ref_row = max(curr_by_row.keys()) if curr_by_row else 0
            if ref_row in curr_by_row and ref_row in prev_by_row:
                lateral_shift = curr_by_row[ref_row] - prev_by_row[ref_row]
                half_w = 424.0
                yaw_rate_relative = lateral_shift / half_w
                return 0.0, yaw_rate_relative, False
            return 0.0, 0.0, False

        shift_px = float(np.median(shifts))
        relative_speed = shift_px * self._fps
        speed_normalized = min(1.0, relative_speed / 200.0)

        ref_row = max(curr_by_row.keys()) if curr_by_row else 0
        if ref_row in curr_by_row and ref_row in prev_by_row:
            lateral_shift = curr_by_row[ref_row] - prev_by_row[ref_row]
            half_w = 424.0
            yaw_rate_relative = lateral_shift / half_w
        else:
            yaw_rate_relative = 0.0

        return speed_normalized, yaw_rate_relative, True

    # ------------------------------------------------------------------
    # Internal: helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _project_points(
        points_px: list[tuple[int, int]],
        H: np.ndarray,
    ) -> list[Optional[tuple[float, float]]]:
        results: list[Optional[tuple[float, float]]] = []
        for u, v in points_px:
            try:
                p = np.array([float(u), float(v), 1.0], dtype=np.float64)
                q = H @ p
                if abs(q[2]) < 1e-9:
                    results.append(None)
                    continue
                x_fwd = float(q[0] / q[2])
                y_left = float(q[1] / q[2])
                if x_fwd > 0.02 and abs(y_left) < 0.5:
                    results.append((x_fwd, y_left))
                else:
                    results.append(None)
            except Exception:
                results.append(None)
        return results

    def _estimate_yaw_rate(
        self,
        curr_valid: list[tuple[float, float]],
        prev_valid: list[tuple[float, float]],
        dt: float,
    ) -> float:
        x_target = 0.3

        def lane_center_at(
            metric_pts: list[tuple[float, float]], x_target: float
        ) -> Optional[float]:
            pts_in_range = [(x, y) for x, y in metric_pts if abs(x - x_target) < 0.15]
            if len(pts_in_range) < 2:
                return None
            ys = [y for _, y in pts_in_range]
            return float(np.median(ys))

        curr_center = lane_center_at(curr_valid, x_target)
        prev_center = lane_center_at(prev_valid, x_target)

        if curr_center is None or prev_center is None:
            return 0.0

        lateral_shift = curr_center - prev_center
        yaw_rate = lateral_shift / (x_target * dt)
        return max(-5.0, min(5.0, yaw_rate))