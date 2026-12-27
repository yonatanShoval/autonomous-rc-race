"""Classical, explainable computer-vision lane detector (zero ground truth).

Designed to run identically on:
- Simulated Board #1 FPV frames (white/cream board, pink mat, clean theme)
- Real onboard FPV frames (e.g., media_1798012540924_154ac09a.jpg)

Pipeline:
1. Crop to road ROI below the horizon cutoff (configurable).
2. Extract illumination-tolerant dark-line response by fusing:
   - LAB L-channel local adaptive thresholding (handles shadows & colored mats)
   - Morphological black-hat filtering (suppresses large dark background blobs)
3. Bright-surface neighborhood guard: ignore dark markings lying on dark floor,
   baseboard, or room clutter rather than on the light/pink track surface.
4. Bottom-up row-wise boundary & dashed-centerline tracker using perspective
   expected lane width w_exp(y) = width_slope * (y - horizon_y).
5. Classify inner dark marks as dashed centerline vs solid outer boundaries.
6. Fit smooth quadratic centerline, compute lookahead target, lateral/heading
   error, curvature proxy, and explicit detection confidence.
7. Provide clean visual debug overlays (cyan boundaries, yellow path, orange
   lookahead dot, dashed hits, mask inset, confidence/status HUD).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from perception.interfaces import (
    CENTERLINE_BOTH_LINES,
    CENTERLINE_DASH_ONLY,
    CENTERLINE_SINGLE_BOUNDARY,
    CENTERLINE_UNAVAILABLE,
    LaneDetector,
    LanePerception,
)
from sim.interfaces import CameraFrame


@dataclass
class DetectorConfig:
    """Tunable parameters for ClassicalLaneDetector (resolution-normalized)."""

    roi_top_frac: float = 0.55         # just below S13b horizon (~0.534 H)
    roi_bottom_frac: float = 0.96      # skip tiny bottom compression/HUD bar
    num_scan_rows: int = 24            # horizontal scan strips in ROI
    lookahead_frac: float = 0.34       # ~0.15m ahead for S13b 3.2cm cam
    # Adaptive + black-hat dark line extraction
    adaptive_block_px: int = 31        # odd window size at ~1280px width (scaled)
    adaptive_c: float = 14.0           # min local darkness delta for lane tape
    blackhat_kernel_px: int = 25       # suppresses broad dark regions (> tape width)
    blackhat_thresh: float = 22.0      # min black-hat contrast response
    min_surface_lightness: float = 82.0  # local LAB L brightness required for board/mat
    min_run_px: int = 2                # min horizontal line segment width
    max_run_px_frac: float = 0.14      # reject wide dark blocks (e.g. doorway/shadow)
    # Perspective lane width prior (fraction of image width vs y below horizon)
    width_at_bottom_frac: float = 0.80 # rough lane width at bottom of frame
    width_at_horizon_frac: float = 0.02 # rough lane width near horizon
    width_tol_low: float = 0.35        # accept observed width >= 0.35 * expected (allows narrow lanes)
    width_tol_high: float = 2.0        # reject overly wide pairs (e.g. board edge)
    # Row-to-row continuity gating (prevents jumping onto far walls/loops)
    max_row_jump_frac: float = 0.085   # max lateral jump per scan row (frac of W)
    max_missed_rows: int = 5           # stop tracing upper rows after sustained gap
    # Temporal smoothing (helps reject single-frame noise/glitches)
    ema_alpha: float = 0.50
    min_rows_for_poly: int = 4
    # Corridor & dashed alignment
    vehicle_margin_frac: float = 0.22  # keep yellow planned path >=22% inside L/R edges
    dashed_align_weight: float = 0.78  # how closely yellow path tracks verified dashes
    apex_outward_frac: float = 0.11    # max outward path shift (frac of lane width) in tight curves


class ClassicalLaneDetector(LaneDetector):
    """Explainable classical CV lane & dashed-centerline detector."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.cfg = config or DetectorConfig()
        self._last_center_x_frac: float = 0.5
        self._last_valid_count: int = 0
        self._prev_lat_err: float = 0.0
        self._prev_hdg_err: float = 0.0
        self._prev_width_ratio: float = 1.0
        self._est_width_scale: float = 1.0  # online lane width scale vs nominal (adapts to narrow/wide tracks)
        self._prev_left_coeffs: Optional[np.ndarray] = None
        self._prev_right_coeffs: Optional[np.ndarray] = None
        self._prev_dash_coeffs: Optional[np.ndarray] = None
        self._temporal_age: int = 999
        self._prev_target_x: Optional[float] = None

    def reset(self) -> None:
        self._last_center_x_frac = 0.5
        self._last_valid_count = 0
        self._prev_lat_err = 0.0
        self._prev_hdg_err = 0.0
        self._prev_width_ratio = 1.0
        self._est_width_scale = 1.0
        self._prev_left_coeffs = None
        self._prev_right_coeffs = None
        self._prev_dash_coeffs = None
        self._temporal_age = 999
        self._prev_target_x = None

    def _expected_width_px(self, y: int, h: int, w: int, roi_top: int) -> float:
        denom = max(1.0, float(h - roi_top))
        t = max(0.0, min(1.0, float(y - roi_top) / denom))
        frac = self.cfg.width_at_horizon_frac + t * (
            self.cfg.width_at_bottom_frac - self.cfg.width_at_horizon_frac
        )
        return frac * w * self._est_width_scale

    def _segment_markings(self, bgr: np.ndarray, roi_top: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return (binary_mask_full, curb_mask_full_or_None) for lane markings."""
        h, w = bgr.shape[:2]
        roi = bgr[roi_top:, :]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        rh, rw = L.shape[:2]
        road_patch = L[int(rh * 0.45) :, int(rw * 0.25) : int(rw * 0.75)]
        road_med_l = float(np.median(road_patch)) if road_patch.size > 0 else float(np.median(L))
        p2, p98 = [float(v) for v in np.percentile(L, [2, 98])]
        mean_l = float(L.mean())
        # Distinguish genuinely dark road surface (bright markings: p98-p50 >= p50-p2)
        # from an underexposed light board (dark markings: p50-p2 > p98-p50).
        bright_outliers = max(0.0, p98 - road_med_l)
        dark_outliers = max(0.0, road_med_l - p2)
        dark_surface = (road_med_l < 92.0) and (bright_outliers >= dark_outliers + 6.0)

        scale = max(0.5, w / 1280.0)
        blk = max(11, int(round(self.cfg.adaptive_block_px * scale)))
        if blk % 2 == 0:
            blk += 1
        bh_k = max(9, int(round(self.cfg.blackhat_kernel_px * scale)))
        if bh_k % 2 == 0:
            bh_k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_k, bh_k))

        curb_full: Optional[np.ndarray] = None
        is_underexposed = False
        if dark_surface:
            # Dark road surface (e.g. dark playmat): extract bright white dashes
            # and red/white alternating curbs via TOPHAT + adaptive bright threshold
            # + red-channel curb contrast.
            L_blur = cv2.GaussianBlur(L, (5, 5), 0)
            adapt = cv2.adaptiveThreshold(
                L_blur,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY,
                blk,
                -12.0,
            )
            th = cv2.morphologyEx(L_blur, cv2.MORPH_TOPHAT, kernel)
            _, th_mask = cv2.threshold(th, 18.0, 255, cv2.THRESH_BINARY)
            white_resp = cv2.bitwise_and(adapt, th_mask)

            # Red-white curb boost: red channel significantly exceeds green/blue
            b_ch, g_ch, r_ch = cv2.split(roi)
            red_ex = cv2.subtract(r_ch, g_ch)
            _, red_mask = cv2.threshold(red_ex, 35, 255, cv2.THRESH_BINARY)
            combined = cv2.bitwise_or(white_resp, red_mask)

            # Dark-surface neighborhood guard: ignore bright walls/ceiling clutter
            dilate_k = max(15, int(round(29 * scale)))
            if dilate_k % 2 == 0:
                dilate_k += 1
            local_dark = cv2.erode(
                L_blur, cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, 7))
            )
            dark_enough = (local_dark <= 115.0).astype(np.uint8) * 255
            combined = cv2.bitwise_and(combined, dark_enough)
            curb_full = np.zeros((h, w), dtype=np.uint8)
            curb_full[roi_top:, :] = cv2.bitwise_and(red_mask, dark_enough)
            is_overexposed = False
        else:
            # Light road surface (Board #1 white/cream or pink mat): dark markings
            is_overexposed = mean_l > 210.0
            is_underexposed = mean_l < 110.0
            # Bright-surface guard must be derived from the ORIGINAL exposure
            # (before CLAHE), otherwise dark-floor texture is amplified and
            # falsely accepted as lane markings under low light.
            L_orig = L
            if is_underexposed:
                clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
                L = clahe.apply(L)
            L_blur = cv2.GaussianBlur(L, (5, 5), 0)

            if is_overexposed:
                adapt_c = 7.5
                bh_thresh = 4.0
            elif is_underexposed:
                adapt_c = 7.5
                bh_thresh = 6.0
            else:
                adapt_c = self.cfg.adaptive_c
                bh_thresh = self.cfg.blackhat_thresh

            adapt = cv2.adaptiveThreshold(
                L_blur,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY_INV,
                blk,
                adapt_c,
            )

            bh = cv2.morphologyEx(L_blur, cv2.MORPH_BLACKHAT, kernel)
            _, bh_mask = cv2.threshold(bh, bh_thresh, 255, cv2.THRESH_BINARY)
            combined = cv2.bitwise_and(adapt, bh_mask)

            dilate_k = max(15, int(round(29 * scale)))
            if dilate_k % 2 == 0:
                dilate_k += 1
            dilate_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, 7))
            if is_overexposed:
                # Board surface is clipped near white; the washed-out floor is
                # only slightly darker. Require a near-saturated neighborhood.
                L_orig_blur = cv2.GaussianBlur(L_orig, (5, 5), 0)
                local_bg = cv2.dilate(L_orig_blur, dilate_rect)
                surf_thresh = max(self.cfg.min_surface_lightness, p98 - 18.0)
            elif is_underexposed:
                # Use pre-CLAHE luminance: lit board is still clearly brighter
                # than the unlit room floor, while post-CLAHE values can overlap.
                L_orig_blur = cv2.GaussianBlur(L_orig, (5, 5), 0)
                local_bg = cv2.dilate(L_orig_blur, dilate_rect)
                surf_thresh = max(24.0, 0.55 * road_med_l)
            else:
                local_bg = cv2.dilate(L_blur, dilate_rect)
                surf_thresh = self.cfg.min_surface_lightness
            bright_enough = (local_bg >= surf_thresh).astype(np.uint8) * 255
            combined = cv2.bitwise_and(combined, bright_enough)

        small_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        if not is_overexposed and not dark_surface:
            combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, small_k)
        if not dark_surface:
            combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, small_k)

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[roi_top:, :] = combined
        self._last_underexposed = bool(is_underexposed)
        self._last_exposure_degraded = bool(is_underexposed or is_overexposed)
        return full_mask, curb_full

    @staticmethod
    def _find_runs(row_slice: np.ndarray, min_w: int, max_w: int) -> List[Tuple[float, int]]:
        """Return list of (centroid_x, run_width) for dark line runs across a band."""
        # Collapse vertical strip (max/mean > threshold) for robustness against dashes/noise
        active = (row_slice.mean(axis=0) > 70).astype(np.uint8)
        if not np.any(active):
            return []
        padded = np.concatenate([[0], active, [0]])
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        runs: List[Tuple[float, int]] = []
        for s, e in zip(starts, ends):
            rw = int(e - s)
            if min_w <= rw <= max_w:
                runs.append((0.5 * (s + e - 1), rw))
        return runs

    def _estimate_horizon_y(self, mask: np.ndarray, roi_top: int, h: int) -> int:
        """Keep configured roi_top, or push slightly lower if extreme top is blank."""
        return roi_top

    @staticmethod
    def _classify_markings(
        roi_mask: np.ndarray,
        curb_roi: Optional[np.ndarray] = None,
        track_cx: Optional[float] = None,
        w_exp_bot: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Separate continuous boundary components from short dashed-centerline segments.

        Uses connected-component geometry (vertical/diagonal span, area, and
        aspect) plus tiny 1-2 px gap bridging (`3x3`) without merging spaced
        dashed centerline segments. On dark-mat tracks with colored curbs
        (`curb_roi`), components containing red-curb pixels are anchored as
        outer boundaries even when alternating white blocks fragment them.
        """
        rh, rw = roi_mask.shape[:2]
        boundary_mask = np.zeros_like(roi_mask)
        dash_mask = np.zeros_like(roi_mask)

        # Bridge only tiny 1-2 px anti-aliasing breaks (3x3 avoids merging separated dashes)
        bridge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        bridged = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, bridge_k)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            bridged, connectivity=8
        )
        if num_labels <= 1:
            return boundary_mask, dash_mask

        # Perspective-aware + spatial-role separation:
        # - Strong continuous components (bh >= 0.30*rh or diag >= 0.62*rh) or
        #   curb-anchored components are always outer boundaries.
        # - Upper-ROI components (cy_frac < 0.42) with bh >= 0.14*rh are outer
        #   boundaries (perspective-compressed far field).
        # - Medium lower-ROI components (bh >= 0.14*rh or diag >= 0.22*rh) that
        #   lie near the outer corridor edges (|cx - track_cx| >= 0.26 * w_exp_bot)
        #   are fragmented outer boundaries (e.g. under over/underexposure),
        #   whereas near-center foreshortened components are dashed centerline.
        min_cont_h_far = max(16, int(round(0.14 * rh)))
        min_cont_h_near = max(36, int(round(0.30 * rh)))
        min_cont_diag_near = max(60, int(round(0.62 * rh)))
        max_blob_area = int(0.22 * rw * rh)
        max_dash_h = max(24, int(round(0.29 * rh)))
        max_dash_diag = max(40, int(round(0.58 * rh)))
        cx_ref = 0.5 * rw if track_cx is None else float(track_cx)
        w_bot = 0.72 * rw if w_exp_bot is None else float(w_exp_bot)
        w_top = 0.08 * rw

        for cid in range(1, num_labels):
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            top_y = int(stats[cid, cv2.CC_STAT_TOP])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 6 or area > max_blob_area:
                continue
            diag = math.hypot(bw, bh)
            cy_frac = (top_y + 0.5 * bh) / max(1.0, float(rh))
            comp_cx = float(centroids[cid][0])
            w_exp_here = w_top + cy_frac * (w_bot - w_top)
            comp_mask = labels == cid
            comp_pixels = comp_mask & (roi_mask > 0)
            has_curb = curb_roi is not None and bool(np.any(comp_mask & (curb_roi > 0)))
            near_outer_edge = abs(comp_cx - cx_ref) >= 0.36 * w_exp_here
            is_upper_only = cy_frac < 0.40
            is_medium_edge = near_outer_edge and (bh >= max(18, int(round(0.16 * rh))) or diag >= max(24, int(round(0.24 * rh)))) and area >= 14
            is_continuous = (
                has_curb
                or bh >= min_cont_h_near
                or diag >= min_cont_diag_near
                or is_medium_edge
                or (is_upper_only and bh >= min_cont_h_far and diag >= max(26, int(round(0.24 * rh))) and area >= 14)
            )
            if is_continuous:
                boundary_mask[comp_pixels] = 255
            elif bh <= max_dash_h and diag <= max_dash_diag and bw <= max(36, int(0.22 * rw)):
                dash_mask[comp_pixels] = 255

        return boundary_mask, dash_mask

    def detect(self, frame: CameraFrame) -> LanePerception:
        t0 = time.perf_counter()
        bgr = frame.image
        if (
            not getattr(frame, "frame_valid", True)
            or bgr is None
            or not isinstance(bgr, np.ndarray)
            or bgr.ndim != 3
            or bgr.size == 0
            or float(bgr.mean()) < 3.5
        ):
            self._temporal_age += 1
            if self._temporal_age > 6:
                self._prev_left_coeffs = None
                self._prev_right_coeffs = None
                self._prev_dash_coeffs = None
            return LanePerception(
                valid=False,
                confidence=0.0,
                status="LOST",
                lateral_error_norm=0.0,
                heading_error_rad=0.0,
                curvature_est=0.0,
                temporal_stability=0.0,
                frame_status="MISSING_FRAME",
                frame_index=frame.frame_index,
                source_name=frame.source_name,
            )

        h, w = bgr.shape[:2]
        roi_top = max(0, min(h - 10, int(round(h * self.cfg.roi_top_frac))))
        roi_bot = max(roi_top + 10, min(h, int(round(h * self.cfg.roi_bottom_frac))))

        full_mask, curb_mask = self._segment_markings(bgr, roi_top)
        horizon_y = self._estimate_horizon_y(full_mask, roi_top, h)

        # Structurally separate continuous boundary candidates from dashed segments
        curb_roi = curb_mask[roi_top:roi_bot, :] if curb_mask is not None else None
        b_roi, d_roi = self._classify_markings(
            full_mask[roi_top:roi_bot, :],
            curb_roi=curb_roi,
            track_cx=self._last_center_x_frac * w,
            w_exp_bot=self._expected_width_px(roi_bot, h, w, horizon_y),
        )
        boundary_mask = np.zeros_like(full_mask)
        dash_mask = np.zeros_like(full_mask)
        boundary_mask[roi_top:roi_bot, :] = b_roi
        dash_mask[roi_top:roi_bot, :] = d_roi

        max_run_w = max(8, int(round(w * self.cfg.max_run_px_frac)))
        band_h = max(3, int(round((roi_bot - roi_top) / max(1, self.cfg.num_scan_rows))))

        # Scan bottom -> top so near-field lane anchors upper rows
        scan_ys = np.linspace(roi_bot - band_h // 2, roi_top + band_h, self.cfg.num_scan_rows).astype(int)

        left_pts: List[Tuple[int, int]] = []
        right_pts: List[Tuple[int, int]] = []
        dashed_pts: List[Tuple[int, int]] = []
        center_samples: List[Tuple[float, float, float]] = []  # (x, y, weight)

        # Anchor bottom row around previous frame center (smoothed toward image center)
        track_cx = self._last_center_x_frac * w
        prev_xl: Optional[float] = None
        prev_xr: Optional[float] = None
        max_jump = max(18.0, self.cfg.max_row_jump_frac * w)
        y_span_roi = max(1.0, float(roi_bot - roi_top))
        use_temporal_prior = self._temporal_age <= 4
        missed_streak = 0
        both_count = 0
        single_count = 0
        dashed_only_count = 0
        width_ratios: List[float] = []
        left_edge_observed_count = 0
        right_edge_observed_count = 0
        left_edge_y_extended_count = 0
        right_edge_y_extended_count = 0

        # S20 provenance instrumentation (observational only — does not affect algorithm)
        centerline_source = CENTERLINE_UNAVAILABLE
        dash_affected_centerline = False
        temporal_candidate_prior_used = False

        for y in scan_ys:
            y0 = max(roi_top, y - band_h // 2)
            y1 = min(roi_bot, y + band_h // 2 + 1)
            if y1 <= y0:
                continue
            b_runs = self._find_runs(boundary_mask[y0:y1, :], self.cfg.min_run_px, max_run_w)
            d_runs = self._find_runs(dash_mask[y0:y1, :], self.cfg.min_run_px, max_run_w)
            if not b_runs and not d_runs:
                missed_streak += 1
                if len(center_samples) >= 3 and missed_streak >= self.cfg.max_missed_rows:
                    break
                continue

            w_exp = self._expected_width_px(int(y), h, w, horizon_y)
            half_exp = 0.5 * w_exp
            yn_row = (float(y) - roi_top) / y_span_roi
            b_centers = np.array([r[0] for r in b_runs], dtype=np.float64) if b_runs else np.empty(0)
            d_centers = np.array([r[0] for r in d_runs], dtype=np.float64) if d_runs else np.empty(0)

            # Continuous boundaries are searched ONLY in b_centers (never dash_mask)
            deadzone = max(6.0, 0.12 * w_exp)
            left_cands = b_centers[b_centers < track_cx - deadzone]
            right_cands = b_centers[b_centers > track_cx + deadzone]

            # Apply row-to-row continuity gate + temporal boundary identity prior
            x_l: Optional[float] = None
            if len(left_cands) > 0:
                if prev_xl is not None:
                    gate = max_jump * (1.0 + 0.35 * missed_streak)
                    diffs = np.abs(left_cands - prev_xl)
                    idx = int(np.argmin(diffs))
                    if diffs[idx] <= gate:
                        x_l = float(left_cands[idx])
                elif use_temporal_prior and self._prev_left_coeffs is not None and len(left_cands) > 1:
                    pred_xl = float(np.polyval(self._prev_left_coeffs, yn_row))
                    diffs = np.abs(left_cands - pred_xl)
                    idx = int(np.argmin(diffs))
                    if diffs[idx] <= 0.18 * w:
                        x_l = float(left_cands[idx])
                        temporal_candidate_prior_used = True
                    else:
                        x_l = float(left_cands[-1])
                elif len(left_cands) > 1 and len(right_cands) > 0:
                    # On initial lock, prefer the OUTERMOST candidate (furthest
                    # from track center) because the actual board edges are
                    # always the outermost boundaries. Omega inner walls and
                    # other spurious components lie closer to center and must
                    # not be mistaken for the true left boundary.
                    x_l = float(left_cands[0])  # left_cands sorted ascending, [0] is outermost
                else:
                    x_l = float(left_cands[-1])

            x_r: Optional[float] = None
            if len(right_cands) > 0:
                if prev_xr is not None:
                    gate = max_jump * (1.0 + 0.35 * missed_streak)
                    diffs = np.abs(right_cands - prev_xr)
                    idx = int(np.argmin(diffs))
                    if diffs[idx] <= gate:
                        x_r = float(right_cands[idx])
                elif use_temporal_prior and self._prev_right_coeffs is not None and len(right_cands) > 1:
                    pred_xr = float(np.polyval(self._prev_right_coeffs, yn_row))
                    diffs = np.abs(right_cands - pred_xr)
                    idx = int(np.argmin(diffs))
                    if diffs[idx] <= 0.18 * w:
                        x_r = float(right_cands[idx])
                        temporal_candidate_prior_used = True
                    else:
                        x_r = float(right_cands[0])
                elif len(right_cands) > 1 and len(left_cands) > 0:
                    # On initial lock, prefer the OUTERMOST candidate (furthest
                    # from track center). Right candidates are sorted ascending,
                    # so [-1] is the outermost (largest x).
                    x_r = float(right_cands[-1])
                else:
                    x_r = float(right_cands[0])

            # Dashed centerline candidate searched ONLY in d_centers near corridor center
            x_d: Optional[float] = None
            if len(d_centers) > 0:
                dash_gate = max(10.0, 0.32 * w_exp)
                mid_d = d_centers[np.abs(d_centers - track_cx) <= dash_gate]
                if len(mid_d) > 0:
                    idx = int(np.argmin(np.abs(mid_d - track_cx)))
                    x_d = float(mid_d[idx])

            # Validate (x_l, x_r) corridor width against perspective expectation
            valid_pair = False
            if x_l is not None and x_r is not None:
                obs_w = x_r - x_l
                # If multiple left/right candidates exist on initial lock and pair is
                # suspiciously narrow (< 0.68 * w_exp), prefer the outer candidate
                # that forms a full-width corridor rather than a (dash, boundary) pair.
                if prev_xl is None and len(left_cands) > 1 and obs_w < 0.68 * w_exp:
                    for alt_xl in left_cands:
                        alt_w = x_r - float(alt_xl)
                        if 0.68 * w_exp <= alt_w <= self.cfg.width_tol_high * w_exp:
                            x_l = float(alt_xl)
                            obs_w = alt_w
                            break
                if prev_xr is None and len(right_cands) > 1 and obs_w < 0.68 * w_exp:
                    for alt_xr in reversed(right_cands):
                        alt_w = float(alt_xr) - x_l
                        if 0.68 * w_exp <= alt_w <= self.cfg.width_tol_high * w_exp:
                            x_r = float(alt_xr)
                            obs_w = alt_w
                            break
                eff_tol_low = 0.66 if getattr(self, "_last_underexposed", False) else self.cfg.width_tol_low
                if eff_tol_low * w_exp <= obs_w <= self.cfg.width_tol_high * w_exp:
                    valid_pair = True
                elif obs_w < eff_tol_low * w_exp:
                    # Pair too narrow: keep whichever is closer to expected half-width
                    err_l = abs((track_cx - x_l) - half_exp)
                    err_r = abs((x_r - track_cx) - half_exp)
                    if err_l <= err_r:
                        x_r = None
                    else:
                        x_l = None
                else:
                    # Pair too wide (e.g., outer board edge shadow): drop the farther one
                    err_l = abs((track_cx - x_l) - half_exp)
                    err_r = abs((x_r - track_cx) - half_exp)
                    if err_l <= err_r:
                        x_r = None
                    else:
                        x_l = None

            if valid_pair and x_l is not None and x_r is not None:
                mid_x = 0.5 * (x_l + x_r)
                # Corridor center comes from boundaries; dashed line is secondary reference
                if x_d is not None and (x_l + 0.18 * (x_r - x_l)) < x_d < (x_r - 0.18 * (x_r - x_l)):
                    dashed_pts.append((int(round(x_d)), int(y)))
                    dash_affected_centerline = True
                    cx_est = 0.76 * mid_x + 0.24 * x_d
                    wt = 1.25
                else:
                    cx_est = mid_x
                    wt = 1.0
                left_pts.append((int(round(x_l)), int(y)))
                right_pts.append((int(round(x_r)), int(y)))
                center_samples.append((cx_est, float(y), wt))
                prev_xl, prev_xr = x_l, x_r
                track_cx = 0.40 * track_cx + 0.60 * cx_est
                both_count += 1
                width_ratios.append((x_r - x_l) / max(1.0, w_exp))
                missed_streak = 0
            elif x_l is not None and x_r is None:
                cx_from_l = x_l + half_exp
                if x_d is not None and x_d > x_l + 0.18 * w_exp and abs(x_d - cx_from_l) < 0.35 * w_exp:
                    dashed_pts.append((int(round(x_d)), int(y)))
                    dash_affected_centerline = True
                    cx_est = 0.60 * cx_from_l + 0.40 * x_d
                    wt = 0.80
                else:
                    cx_est = cx_from_l
                    wt = 0.55
                left_pts.append((int(round(x_l)), int(y)))
                center_samples.append((cx_est, float(y), wt))
                prev_xl = x_l
                track_cx = 0.45 * track_cx + 0.55 * cx_est
                single_count += 1
                missed_streak = 0
            elif x_r is not None and x_l is None:
                cx_from_r = x_r - half_exp
                if x_d is not None and x_d < x_r - 0.18 * w_exp and abs(x_d - cx_from_r) < 0.35 * w_exp:
                    dashed_pts.append((int(round(x_d)), int(y)))
                    dash_affected_centerline = True
                    cx_est = 0.60 * cx_from_r + 0.40 * x_d
                    wt = 0.80
                else:
                    cx_est = cx_from_r
                    wt = 0.55
                right_pts.append((int(round(x_r)), int(y)))
                center_samples.append((cx_est, float(y), wt))
                prev_xr = x_r
                track_cx = 0.45 * track_cx + 0.55 * cx_est
                single_count += 1
                missed_streak = 0
            elif x_d is not None:
                # Only dashed segment visible on this row — low weight, never a boundary
                dashed_pts.append((int(round(x_d)), int(y)))
                center_samples.append((x_d, float(y), 0.35))
                dash_affected_centerline = True
                track_cx = 0.60 * track_cx + 0.40 * x_d
                dashed_only_count += 1
                missed_streak = 0
            else:
                missed_streak += 1
                if len(center_samples) >= 3 and missed_streak >= self.cfg.max_missed_rows:
                    break

        total_hits = len(center_samples)
        dashed_detected = len(dashed_pts) >= 2
        left_edge_observed_count = len(left_pts)
        right_edge_observed_count = len(right_pts)

        if total_hits < 2:
            # Decay tracked center back gently toward center so recovery stays stable
            self._last_center_x_frac = 0.85 * self._last_center_x_frac + 0.15 * 0.5
            self._last_valid_count = 0
            self._temporal_age += 1
            if self._temporal_age > 6:
                self._prev_left_coeffs = None
                self._prev_right_coeffs = None
                self._prev_dash_coeffs = None
            ms = (time.perf_counter() - t0) * 1000.0
            return LanePerception(
                valid=False,
                confidence=0.0,
                status="LOST",
                lateral_error_norm=self._prev_lat_err * 0.85,
                heading_error_rad=0.0,
                curvature_est=0.0,
                roi_top_y=roi_top,
                mask=full_mask,
                processing_ms=ms,
                frame_index=frame.frame_index,
                source_name=frame.source_name,
                temporal_stability=0.0,
                frame_status="NO_DETECTION",
            )

        # Weighted smooth fit x(y) = a*y^2 + b*y + c
        ys = np.array([p[1] for p in center_samples], dtype=np.float64)
        xs = np.array([p[0] for p in center_samples], dtype=np.float64)
        wts = np.array([p[2] for p in center_samples], dtype=np.float64)

        # Normalize y to [0, 1] over ROI for numerically stable polynomial fit
        y_span = max(1.0, float(roi_bot - roi_top))
        yn = (ys - roi_top) / y_span
        if total_hits >= self.cfg.min_rows_for_poly and (yn.max() - yn.min()) > 0.18:
            coeffs = np.polyfit(yn, xs, deg=2, w=wts)
            # Mild regularization guard against wild quadratic whipsaw
            if abs(coeffs[0]) > 0.65 * w:
                lin = np.polyfit(yn, xs, deg=1, w=wts)
                coeffs = np.array([0.0, lin[0], lin[1]])
        else:
            lin = np.polyfit(yn, xs, deg=1, w=wts)
            coeffs = np.array([0.0, lin[0], lin[1]])

        # Evaluate smooth corridor center across detected y span
        y_eval_min = max(roi_top, int(ys.min()))
        y_eval_max = min(roi_bot, int(ys.max()))
        y_eval = np.linspace(y_eval_max, y_eval_min, 24)
        yn_eval = (y_eval - roi_top) / y_span
        x_eval = np.polyval(coeffs, yn_eval)

        # Align yellow planned trajectory with verified physical dashed centerline
        # when >= 3 in-corridor dashes span the road, while falling back to the
        # boundary midpoint where dashes are absent and clamping strictly inside
        # safe vehicle-clearance bounds [x_l + margin, x_r - margin].
        if len(dashed_pts) >= 3:
            # Reject isolated far-field dash outliers that deviate > 0.22*w from corridor center
            corr_d_x = np.polyval(coeffs, (np.array([p[1] for p in dashed_pts], dtype=np.float64) - roi_top) / y_span)
            in_corr_dashes = [
                p for p, cx_c in zip(dashed_pts, corr_d_x) if abs(p[0] - cx_c) <= 0.22 * w
            ]
            if len(in_corr_dashes) >= 3:
                d_ys = np.array([p[1] for p in in_corr_dashes], dtype=np.float64)
                d_xs = np.array([p[0] for p in in_corr_dashes], dtype=np.float64)
                d_yn = (d_ys - roi_top) / y_span
                if (d_yn.max() - d_yn.min()) > 0.14:
                    d_deg = 2 if len(in_corr_dashes) >= 5 and (d_yn.max() - d_yn.min()) > 0.25 else 1
                    d_coeffs = np.polyfit(d_yn, d_xs, deg=d_deg)
                    if d_deg == 2 and abs(d_coeffs[0]) > 0.65 * w:
                        lin_d = np.polyfit(d_yn, d_xs, deg=1)
                        d_coeffs = np.array([0.0, lin_d[0], lin_d[1]])
                    x_dash_eval = np.polyval(d_coeffs, yn_eval)
                    w_align = self.cfg.dashed_align_weight
                    x_eval = (1.0 - w_align) * x_eval + w_align * x_dash_eval
                    dash_affected_centerline = True
                    coeffs = np.polyfit(yn_eval, x_eval, deg=2)

        # Clamp planned yellow path strictly inside safe corridor margins
        # (reconstruct missing upper/lower boundary rows geometrically via w_exp(y)
        # instead of flat np.interp clamping, and keep aligned with dashed centerline)
        if len(left_pts) >= 2 and len(right_pts) >= 2:
            l_ys = np.array([p[1] for p in left_pts], dtype=np.float64)
            l_xs = np.array([p[0] for p in left_pts], dtype=np.float64)
            r_ys = np.array([p[1] for p in right_pts], dtype=np.float64)
            r_xs = np.array([p[0] for p in right_pts], dtype=np.float64)
            l_interp = np.interp(y_eval, l_ys[::-1], l_xs[::-1])
            r_interp = np.interp(y_eval, r_ys[::-1], r_xs[::-1])
            w_exp_eval = np.array(
                [self._expected_width_px(int(round(yv)), h, w, horizon_y) for yv in y_eval],
                dtype=np.float64,
            )
            l_min_y, l_max_y = float(l_ys.min()), float(l_ys.max())
            r_min_y, r_max_y = float(r_ys.min()), float(r_ys.max())
            l_out = (y_eval < l_min_y) | (y_eval > l_max_y)
            r_in = (y_eval >= r_min_y) & (y_eval <= r_max_y)
            left_edge_y_extended_count = int(np.sum(l_out & r_in))
            l_interp = np.where(l_out & r_in, r_interp - w_exp_eval, l_interp)
            r_out = (y_eval < r_min_y) | (y_eval > r_max_y)
            l_in = (y_eval >= l_min_y) & (y_eval <= l_max_y)
            right_edge_y_extended_count = int(np.sum(r_out & l_in))
            r_interp = np.where(r_out & l_in, l_interp + w_exp_eval, r_interp)

            eff_margin = self.cfg.vehicle_margin_frac
            if self._est_width_scale < 0.90:
                eff_margin = min(0.32, eff_margin + 0.40 * (0.90 - self._est_width_scale))
            curv_signed = float(-(2.0 * coeffs[0]) / max(1.0, w))
            abs_curv = abs(curv_signed)
            self._center_curv_est = curv_signed
            span_lr = np.maximum(10.0, r_interp - l_interp)
            if both_count >= 5 and abs_curv > 0.10 and not getattr(self, "_last_exposure_degraded", False):
                # Enter tight corners wide: offset the planned path toward the
                # OUTSIDE of the bend (racing-line style) so the vehicle does
                # not clip the inside apex when steering is near its limit.
                # Only do this when there is outside room left; do NOT push a
                # path that is already at the outside boundary farther out.
                ramp = min(1.0, (abs_curv - 0.10) / 0.35)
                mid_lr = 0.5 * (l_interp + r_interp)
                path_off = (x_eval - mid_lr) / np.maximum(1.0, span_lr)
                if curv_signed > 0:
                    entry_room = np.clip((0.12 - path_off) / 0.30, 0.0, 1.0)
                else:
                    entry_room = np.clip((path_off + 0.12) / 0.30, 0.0, 1.0)
                sweep_frac = self.cfg.apex_outward_frac * ramp * entry_room
                x_eval = x_eval + (sweep_frac if curv_signed > 0 else -sweep_frac) * span_lr
            apex_bias = min(0.08, 0.12 * max(0.0, abs_curv - 0.25))
            l_margin_frac = eff_margin + (apex_bias if curv_signed > 0.25 else 0.0)
            r_margin_frac = eff_margin + (apex_bias if curv_signed < -0.25 else 0.0)
            x_eval = np.clip(x_eval, l_interp + l_margin_frac * span_lr, r_interp - r_margin_frac * span_lr)
            coeffs = np.polyfit(yn_eval, x_eval, deg=2)

        path_pts = [
            (int(round(max(0, min(w - 1, xv)))), int(round(yv)))
            for xv, yv in zip(x_eval, y_eval)
        ]

        # Curvature- & corridor-width-adaptive lookahead distance:
        # shorten lookahead in tight curves or narrow lanes to prevent inside-apex
        # corner cutting while keeping longer lookahead on open straights.
        curv_preview = abs(float(getattr(self, "_center_curv_est", -(2.0 * coeffs[0]) / max(1.0, w))))
        adapt_look_frac = self.cfg.lookahead_frac
        if curv_preview > 0.35 or self._est_width_scale < 0.90:
            shrink = min(0.11, 0.06 * max(0.0, curv_preview - 0.35) + 0.30 * max(0.0, 0.90 - self._est_width_scale))
            adapt_look_frac = max(0.21, adapt_look_frac - shrink)
        target_y = float(roi_bot - adapt_look_frac * (roi_bot - roi_top))
        target_y = max(float(y_eval_min), min(float(y_eval_max), target_y))
        target_yn = (target_y - roi_top) / y_span
        raw_target_x = float(np.polyval(coeffs, target_yn))
        if self._prev_target_x is not None and self._temporal_age <= 2 and abs(raw_target_x - self._prev_target_x) < 0.25 * w:
            target_x = 0.70 * raw_target_x + 0.30 * self._prev_target_x
        else:
            target_x = raw_target_x
        self._prev_target_x = target_x
        target_x_clamped = max(0.0, min(float(w - 1), target_x))
        lookahead_pt = (int(round(target_x_clamped)), int(round(target_y)))

        # Blend lookahead target with near-field corridor center to prevent
        # inside-apex corner cutting on tight/narrow tracks.
        cx_img = 0.5 * w
        near_ctrl_y = float(roi_bot - 0.14 * (roi_bot - roi_top))
        near_ctrl_yn = (near_ctrl_y - roi_top) / y_span
        near_ctrl_x = float(np.polyval(coeffs, near_ctrl_yn))
        lat_look = (cx_img - target_x) / cx_img
        lat_near_ctrl = (cx_img - near_ctrl_x) / cx_img
        # Increase near-field weight when close to a boundary to prevent apex clipping
        near_w = 0.38 + min(0.18, 0.40 * max(0.0, abs(lat_near_ctrl) - 0.18))
        raw_lat = (1.0 - near_w) * lat_look + near_w * lat_near_ctrl
        raw_lat = max(-1.2, min(1.2, raw_lat))
        prev_lat_err = self._prev_lat_err
        lat_err = self.cfg.ema_alpha * raw_lat + (1.0 - self.cfg.ema_alpha) * self._prev_lat_err
        self._prev_lat_err = lat_err

        # Perspective-invariant road heading error:
        # On a straight road parallel to the car, (x(y) - cx_img) / (y - horizon_y)
        # is constant even when the car is laterally offset, so raw dx/dy would
        # falsely report a heading error due to perspective convergence.
        # Measuring the change in normalized lateral offset between near and far
        # road rows isolates true road yaw / curve direction!
        y_near = float(y_eval[min(len(y_eval) - 1, 2)])
        x_near = float(x_eval[min(len(x_eval) - 1, 2)])
        y_far_idx = max(2, int(round(0.60 * (len(y_eval) - 1))))
        y_far = float(y_eval[y_far_idx])
        x_far = float(x_eval[y_far_idx])
        lat_near = (cx_img - x_near) / max(12.0, y_near - horizon_y)
        lat_far = (cx_img - x_far) / max(12.0, y_far - horizon_y)
        heading_err = float(math.atan(max(-1.5, min(1.5, lat_far - lat_near))))

        # Signed curvature proxy (2*a normalized by image width) from the
        # centerline fit BEFORE the outward apex offset was applied.
        curvature_est = float(getattr(self, "_center_curv_est", -(2.0 * coeffs[0]) / max(1.0, w)))

        # Explicit detection status and confidence
        if both_count >= 3:
            status = "BOTH_LINES"
        elif len(left_pts) >= 2 and len(left_pts) >= len(right_pts):
            status = "LEFT_ONLY"
        elif len(right_pts) >= 2:
            status = "RIGHT_ONLY"
        else:
            status = "DASHED_ONLY"

        # S20 provenance: status-derived classification only (not per-sample provenance)
        if status == "BOTH_LINES":
            centerline_source = CENTERLINE_BOTH_LINES
        elif status in ("LEFT_ONLY", "RIGHT_ONLY"):
            centerline_source = CENTERLINE_SINGLE_BOUNDARY
        elif status == "DASHED_ONLY":
            centerline_source = CENTERLINE_DASH_ONLY
        else:
            centerline_source = CENTERLINE_UNAVAILABLE

        row_cov = min(1.0, total_hits / max(1.0, self.cfg.num_scan_rows * 0.72))
        dual_ratio = both_count / max(1.0, float(total_hits))
        dashed_bonus = 0.12 if dashed_detected else 0.0
        conf = 0.45 * row_cov + 0.45 * dual_ratio + dashed_bonus
        if status in ("LEFT_ONLY", "RIGHT_ONLY"):
            conf = min(conf, 0.72)
        elif status == "DASHED_ONLY":
            conf = min(conf, 0.48)
        elif status == "BOTH_LINES" and min(len(left_pts), len(right_pts)) < 6:
            # Asymmetric boundary coverage: expose higher uncertainty than full dual lock
            conf = min(conf, 0.62)
        conf = float(max(0.05, min(1.0, conf)))

        # Update temporal anchor and stability metric
        jitter = abs(lat_err - prev_lat_err) + 0.5 * abs(heading_err - self._prev_hdg_err)
        stability = float(max(0.1, min(1.0, math.exp(-2.8 * jitter))))
        self._prev_hdg_err = heading_err
        if width_ratios:
            med_wr = float(np.median(width_ratios))
            w_ratio = 0.4 * med_wr + 0.6 * self._prev_width_ratio
            self._prev_width_ratio = w_ratio
            # Slowly adapt expected lane width scale within physical bounds [0.40..1.10].
            # Freeze it under over/underexposure: degraded contrast can produce
            # too-wide pairs, and adapting to them biases the planned centerline.
            if both_count >= 5 and not getattr(self, "_last_exposure_degraded", False):
                target_scale = max(0.40, min(1.10, self._est_width_scale * med_wr))
                self._est_width_scale = 0.92 * self._est_width_scale + 0.08 * target_scale
        else:
            w_ratio = self._prev_width_ratio

        near_yn = (roi_bot - 0.12 * y_span - roi_top) / y_span
        near_x = float(np.polyval(coeffs, near_yn))
        near_frac = max(0.10, min(0.90, near_x / w))
        self._last_center_x_frac = 0.60 * self._last_center_x_frac + 0.40 * near_frac
        self._last_valid_count += 1
        self._temporal_age = 0

        # Persist independent L / R / dashed polynomial models for temporal gating
        if len(left_pts) >= 5:
            lys = np.array([p[1] for p in left_pts], dtype=np.float64)
            lxs = np.array([p[0] for p in left_pts], dtype=np.float64)
            lyn = (lys - roi_top) / y_span
            if (lyn.max() - lyn.min()) > 0.16:
                lc = np.polyfit(lyn, lxs, deg=1)
                self._prev_left_coeffs = (
                    0.65 * lc + 0.35 * self._prev_left_coeffs
                    if self._prev_left_coeffs is not None and abs(np.polyval(lc, 0.7) - np.polyval(self._prev_left_coeffs, 0.7)) < 0.12 * w
                    else lc
                )
        if len(right_pts) >= 5:
            rys = np.array([p[1] for p in right_pts], dtype=np.float64)
            rxs = np.array([p[0] for p in right_pts], dtype=np.float64)
            ryn = (rys - roi_top) / y_span
            if (ryn.max() - ryn.min()) > 0.16:
                rc = np.polyfit(ryn, rxs, deg=1)
                self._prev_right_coeffs = (
                    0.65 * rc + 0.35 * self._prev_right_coeffs
                    if self._prev_right_coeffs is not None and abs(np.polyval(rc, 0.7) - np.polyval(self._prev_right_coeffs, 0.7)) < 0.12 * w
                    else rc
                )
        if len(dashed_pts) >= 3:
            dys = np.array([p[1] for p in dashed_pts], dtype=np.float64)
            dxs = np.array([p[0] for p in dashed_pts], dtype=np.float64)
            dyn = (dys - roi_top) / y_span
            if (dyn.max() - dyn.min()) > 0.14:
                self._prev_dash_coeffs = np.polyfit(dyn, dxs, deg=1)

        corridor_w_px = self._expected_width_px(int(round(target_y)), h, w, horizon_y)
        is_ux = bool(getattr(self, "_last_underexposed", False))
        if is_ux:
            conf = min(conf, 0.55)
        # --- Enhanced uncertainty (WP4) ---
        # Computed from multiple measurable detection properties. Additive only:
        # affects the `uncertainty` output field, NOT `confidence` or any
        # existing perception decision.
        uncertainty_components = [1.0 - conf]  # base: inverse confidence

        # Boundary availability: partial visibility reduces certainty
        if status in ("LEFT_ONLY", "RIGHT_ONLY"):
            uncertainty_components.append(0.25)
        elif status == "DASHED_ONLY":
            uncertainty_components.append(0.45)
        elif status == "LOST":
            uncertainty_components.append(1.0)

        # Temporal instability: jitter between frames
        uncertainty_components.append(0.5 * (1.0 - stability))

        # Corridor width inconsistency: deviation from expected width
        if width_ratios:
            med_wr = float(np.median(width_ratios))
            width_consistency = abs(med_wr - 1.0)
            uncertainty_components.append(min(0.3, width_consistency))

        # Frame age / temporal staleness
        uncertainty_components.append(min(0.2, 0.05 * self._temporal_age))

        # Underexposure or overexposure degrades measurement reliability
        if is_ux or getattr(self, "_last_exposure_degraded", False):
            uncertainty_components.append(0.12)

        # Combine: most conservative (max) but capped at 1.0
        uncertainty = float(max(0.0, min(1.0, max(uncertainty_components))))

        ms = (time.perf_counter() - t0) * 1000.0
        return LanePerception(
            valid=True,
            confidence=conf,
            status=status,
            lateral_error_norm=lat_err,
            heading_error_rad=heading_err,
            curvature_est=curvature_est,
            lookahead_pt=lookahead_pt,
            path_points_px=path_pts,
            left_edge_px=left_pts,
            right_edge_px=right_pts,
            dashed_points_px=dashed_pts,
            dashed_detected=dashed_detected,
            roi_top_y=roi_top,
            mask=full_mask,
            processing_ms=ms,
            frame_index=frame.frame_index,
            source_name=frame.source_name,
            detected_lane_width_norm=w_ratio,
            temporal_stability=stability,
            frame_status="OK",
            uncertainty=uncertainty,
            corridor_width_px=corridor_w_px,
            left_edge_observed_count=left_edge_observed_count,
            right_edge_observed_count=right_edge_observed_count,
            left_edge_y_extended_count=left_edge_y_extended_count,
            right_edge_y_extended_count=right_edge_y_extended_count,
            centerline_source=centerline_source,
            dash_affected_centerline=dash_affected_centerline,
            temporal_candidate_prior_used=temporal_candidate_prior_used,
        )


def render_debug_overlay(
    image_bgr: np.ndarray,
    perception: LanePerception,
    show_mask_inset: bool = True,
    controller_label: Optional[str] = None,
    steer_pct: Optional[float] = None,
    speed_pct: Optional[float] = None,
) -> np.ndarray:
    """Render clear CV debug overlay onto a copy of the FPV camera image."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]

    # Subtle ROI horizon cutoff line
    cv2.line(vis, (0, perception.roi_top_y), (w - 1, perception.roi_top_y), (180, 180, 80), 1)

    # Semi-transparent cyan lane corridor fill if both edges present
    if len(perception.left_edge_px) >= 2 and len(perception.right_edge_px) >= 2:
        poly = np.array(
            perception.left_edge_px + list(reversed(perception.right_edge_px)),
            dtype=np.int32,
        )
        overlay = vis.copy()
        cv2.fillPoly(overlay, [poly], (210, 210, 80))  # light cyan BGR
        cv2.addWeighted(overlay, 0.24, vis, 0.76, 0, vis)

    # Detected left outer boundary (bright blue-cyan) and right outer boundary (bright green-teal)
    if len(perception.left_edge_px) >= 2:
        cv2.polylines(
            vis,
            [np.array(perception.left_edge_px, dtype=np.int32)],
            False,
            (255, 195, 30),
            3,
            cv2.LINE_AA,
        )
        lx, ly = perception.left_edge_px[0]
        cv2.putText(vis, "L", (max(4, lx - 14), min(h - 6, ly - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 195, 30), 2)
    if len(perception.right_edge_px) >= 2:
        cv2.polylines(
            vis,
            [np.array(perception.right_edge_px, dtype=np.int32)],
            False,
            (90, 245, 70),
            3,
            cv2.LINE_AA,
        )
        rx, ry = perception.right_edge_px[0]
        cv2.putText(vis, "R", (min(w - 18, rx + 6), min(h - 6, ry - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 245, 70), 2)

    # Dashed centerline detections (magenta markers + thin connector)
    if len(perception.dashed_points_px) >= 2:
        for i in range(len(perception.dashed_points_px) - 1):
            p0 = perception.dashed_points_px[i]
            p1 = perception.dashed_points_px[i + 1]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 45:
                cv2.line(vis, p0, p1, (220, 90, 255), 1, cv2.LINE_AA)
    for px, py in perception.dashed_points_px:
        cv2.circle(vis, (px, py), 4, (220, 90, 255), -1)

    # Estimated corridor center path (bold yellow line)
    if len(perception.path_points_px) >= 2:
        cv2.polylines(
            vis,
            [np.array(perception.path_points_px, dtype=np.int32)],
            False,
            (0, 240, 255),
            4,
            cv2.LINE_AA,
        )

    # Lookahead target point (orange circle)
    if perception.lookahead_pt is not None:
        cv2.circle(vis, perception.lookahead_pt, 9, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, perception.lookahead_pt, 9, (255, 255, 255), 2, cv2.LINE_AA)

    # Center reference crosshair
    cv2.line(vis, (w // 2 - 12, h - 18), (w // 2 + 12, h - 18), (220, 220, 220), 1)
    cv2.line(vis, (w // 2, h - 28), (w // 2, h - 8), (220, 220, 220), 1)

    # Top status banner
    conf_pct = int(round(perception.confidence * 100))
    unc_pct = int(round(getattr(perception, "uncertainty", 1.0 - perception.confidence) * 100))
    prefix = f"{controller_label} | " if controller_label else ""
    banner = (
        f"{prefix}CONF:{conf_pct}% UNC:{unc_pct}% | {perception.status} | "
        f"L:{len(perception.left_edge_px)} R:{len(perception.right_edge_px)} D:{len(perception.dashed_points_px)} | {perception.processing_ms:.1f}ms"
    )
    cv2.rectangle(vis, (8, 8), (min(w - 8, 16 + len(banner) * 10), 38), (20, 20, 20), -1)
    color = (80, 255, 120) if perception.confidence >= 0.6 else (0, 210, 255) if perception.valid else (60, 60, 255)
    cv2.putText(vis, banner, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)

    # Optional bottom steering/throttle readout (inspired by reference simulator)
    if steer_pct is not None and speed_pct is not None:
        box_w, box_h = 190, 56
        bx0 = (w - box_w) // 2
        by0 = h - box_h - 10
        overlay = vis.copy()
        cv2.rectangle(overlay, (bx0, by0), (bx0 + box_w, by0 + box_h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.68, vis, 0.32, 0, vis)
        cv2.putText(vis, f"Steer: {steer_pct:+.0f}%", (bx0 + 16, by0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 240, 110), 2)
        cv2.putText(vis, f"Speed: {speed_pct:.0f}%", (bx0 + 16, by0 + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 240, 110), 2)

    # Optional small binary mask inset (bottom-left)
    if show_mask_inset and perception.mask is not None:
        mw = max(120, int(w * 0.22))
        mh = max(68, int(mw * h / w))
        m_small = cv2.resize(perception.mask, (mw, mh), interpolation=cv2.INTER_NEAREST)
        m_bgr = cv2.cvtColor(m_small, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(m_bgr, (0, 0), (mw - 1, mh - 1), (200, 200, 200), 1)
        cv2.putText(m_bgr, "CV MASK", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        vis[h - mh - 8 : h - 8, 8 : 8 + mw] = m_bgr

    return vis
