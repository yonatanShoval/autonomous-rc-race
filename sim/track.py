"""Closed-loop track geometry.

Defines a rounded-oval (stadium) centerline. Inner and outer lane boundaries
are derived by perpendicular offset from the centerline using vertex normals
for smooth joins. All units in meters.

The geometry is modular: replace build_centerline() with real track data when
available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Track:
    centerline: List[Tuple[float, float]]   # closed loop, first != last
    width: float
    straight_len: float
    curve_radius: float

    def __post_init__(self) -> None:
        if len(self.centerline) < 3:
            raise ValueError("track needs at least 3 centerline points")
        if self.width <= 0:
            raise ValueError("track width must be positive")
        if self.straight_len < 0:
            raise ValueError("straight length must be non-negative")
        if self.curve_radius < 0:
            raise ValueError("curve radius must be non-negative")

        # Precompute segment lengths, headings, and cumulative arclengths
        self._seg_lengths: List[float] = []
        self._seg_headings: List[float] = []
        self._seg_cum_s: List[float] = []
        n = len(self.centerline)
        acc = 0.0
        for i in range(n):
            x0, y0 = self.centerline[i]
            x1, y1 = self.centerline[(i + 1) % n]
            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy)
            if length <= 0:
                raise ValueError("zero-length segment in centerline")
            self._seg_lengths.append(length)
            self._seg_headings.append(math.atan2(dy, dx))
            self._seg_cum_s.append(acc)
            acc += length
        self._total_length = float(acc)

    def total_length(self) -> float:
        return self._total_length

    def sample(self, s: float) -> Tuple[float, float, float]:
        """Return (x, y, heading) at arclength s along the closed centerline."""
        n = len(self.centerline)
        s = s % self._total_length
        acc = 0.0
        for i in range(n):
            seg = self._seg_lengths[i]
            if acc + seg >= s - 1e-12:
                t = (s - acc) / seg if seg > 0 else 0.0
                x0, y0 = self.centerline[i]
                x1, y1 = self.centerline[(i + 1) % n]
                x = x0 + t * (x1 - x0)
                y = y0 + t * (y1 - y0)
                return x, y, self._seg_headings[i]
            acc += seg
        x0, y0 = self.centerline[0]
        return x0, y0, self._seg_headings[0]

    def nearest_point(self, x: float, y: float) -> Tuple[float, float, float, float, float]:
        """Find closest point on the closed centerline (EVALUATION ONLY).

        Never expose the result of this method to perception or control.

        Returns:
            (arclength_s, signed_lateral_error, closest_x, closest_y, tangent_heading)
            where positive signed_lateral_error is to the LEFT of the tangent heading.
        """
        n = len(self.centerline)
        best_dist_sq = float("inf")
        best_s = 0.0
        best_err = 0.0
        best_cx = self.centerline[0][0]
        best_cy = self.centerline[0][1]
        best_h = self._seg_headings[0]

        acc = 0.0
        for i in range(n):
            x0, y0 = self.centerline[i]
            x1, y1 = self.centerline[(i + 1) % n]
            dx = x1 - x0
            dy = y1 - y0
            seg_len = self._seg_lengths[i]
            seg_len_sq = seg_len * seg_len
            if seg_len_sq > 0.0:
                t = ((x - x0) * dx + (y - y0) * dy) / seg_len_sq
                t = max(0.0, min(1.0, t))
            else:
                t = 0.0
            cx = x0 + t * dx
            cy = y0 + t * dy
            ex = x - cx
            ey = y - cy
            d2 = ex * ex + ey * ey
            if d2 < best_dist_sq:
                best_dist_sq = d2
                best_s = acc + t * seg_len
                h = self._seg_headings[i]
                nx = -math.sin(h)
                ny = math.cos(h)
                best_err = ex * nx + ey * ny
                best_cx = cx
                best_cy = cy
                best_h = h
            acc += seg_len

        return best_s, best_err, best_cx, best_cy, best_h

    def _project_segment(self, i: int, x: float, y: float) -> Tuple[float, float, float, float, float, float]:
        """Project (x, y) onto segment i -> (d2, s, signed_err, cx, cy, heading)."""
        n = len(self.centerline)
        x0, y0 = self.centerline[i]
        x1, y1 = self.centerline[(i + 1) % n]
        dx = x1 - x0
        dy = y1 - y0
        seg_len = self._seg_lengths[i]
        seg_len_sq = seg_len * seg_len
        t = ((x - x0) * dx + (y - y0) * dy) / seg_len_sq if seg_len_sq > 0.0 else 0.0
        t = max(0.0, min(1.0, t))
        cx = x0 + t * dx
        cy = y0 + t * dy
        ex = x - cx
        ey = y - cy
        d2 = ex * ex + ey * ey
        h = self._seg_headings[i]
        nx = -math.sin(h)
        ny = math.cos(h)
        err = ex * nx + ey * ny
        s = self._seg_cum_s[i] + t * seg_len
        return d2, s, err, cx, cy, h

    def _arc_delta(self, s_a: float, s_b: float) -> float:
        """Signed shortest arclength delta (s_b - s_a) on closed loop."""
        total = self._total_length
        d = (s_b - s_a) % total
        if d > 0.5 * total:
            d -= total
        return d

    def nearest_point_continuous(
        self,
        x: float,
        y: float,
        prev_s: Optional[float] = None,
        max_back_m: float = 0.08,
        max_fwd_m: float = 0.22,
        expected_heading: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float, bool, bool]:
        """Continuous track projection using local arclength continuity (EVALUATION ONLY).

        Returns:
            (s, signed_err, cx, cy, tangent_heading, projection_valid, branch_ambiguous)
        """
        n = len(self.centerline)
        total = self._total_length

        # Global search (used for initial lock and ambiguity detection)
        glob_best = (float("inf"), 0.0, 0.0, self.centerline[0][0], self.centerline[0][1], self._seg_headings[0])
        for i in range(n):
            cand = self._project_segment(i, x, y)
            if cand[0] < glob_best[0]:
                glob_best = cand

        if prev_s is None:
            # Initial lock: prefer heading-consistent segment if available within 2*width
            best = glob_best
            if expected_heading is not None:
                best_aligned = None
                for i in range(n):
                    cand = self._project_segment(i, x, y)
                    dh = math.atan2(
                        math.sin(cand[5] - expected_heading),
                        math.cos(cand[5] - expected_heading),
                    )
                    if abs(dh) <= 0.65 * math.pi and math.sqrt(cand[0]) <= max(0.15, 1.5 * self.width):
                        if best_aligned is None or cand[0] < best_aligned[0]:
                            best_aligned = cand
                if best_aligned is not None:
                    best = best_aligned
            valid = math.sqrt(best[0]) <= max(0.30, 3.0 * self.width)
            return best[1], best[2], best[3], best[4], best[5], valid, False

        # Local arclength window around prev_s (handles wraparound)
        prev_mod = prev_s % total
        loc_best = None
        for i in range(n):
            seg_mid = (self._seg_cum_s[i] + 0.5 * self._seg_lengths[i]) % total
            ds_mid = self._arc_delta(prev_mod, seg_mid)
            if -max_back_m - 0.5 * self._seg_lengths[i] <= ds_mid <= max_fwd_m + 0.5 * self._seg_lengths[i]:
                cand = self._project_segment(i, x, y)
                if loc_best is None or cand[0] < loc_best[0]:
                    loc_best = cand

        if loc_best is None:
            valid = math.sqrt(glob_best[0]) <= max(0.30, 3.0 * self.width)
            return glob_best[1], glob_best[2], glob_best[3], glob_best[4], glob_best[5], valid, True

        loc_dist = math.sqrt(loc_best[0])
        glob_dist = math.sqrt(glob_best[0])
        # Branch ambiguity: global closest is on a distant branch (> 0.25 * total_length away)
        # and is comparably close or closer than the continuous local branch.
        branch_ambiguous = (
            abs(self._arc_delta(loc_best[1], glob_best[1])) > 0.22 * total
            and glob_dist <= loc_dist + 0.02
        )
        max_plausible = max(0.30, 3.0 * self.width)
        valid = loc_dist <= max_plausible
        return loc_best[1], loc_best[2], loc_best[3], loc_best[4], loc_best[5], valid, branch_ambiguous

    @staticmethod
    def vehicle_footprint_corners(
        x: float,
        y: float,
        heading: float,
        length_m: float = 0.06,
        width_m: float = 0.035,
        rear_overhang_m: float = 0.008,
    ) -> List[Tuple[float, float]]:
        """Return 4 oriented 2D bounding-box corners (FL, FR, RR, RL) in world meters.

        Rear axle is at (x, y); body extends (length_m - rear_overhang_m) forward
        and rear_overhang_m behind.
        """
        ch = math.cos(heading)
        sh = math.sin(heading)
        fwd = length_m - rear_overhang_m
        back = -rear_overhang_m
        hw = 0.5 * width_m
        mid_x = 0.5 * (fwd + back)
        local = [
            (fwd, hw),
            (mid_x, hw),
            (back, hw),
            (back, -hw),
            (mid_x, -hw),
            (fwd, -hw),
        ]
        return [(x + lx * ch - ly * sh, y + lx * sh + ly * ch) for lx, ly in local]

    def evaluate_footprint(
        self,
        x: float,
        y: float,
        heading: float,
        prev_s: Optional[float] = None,
        max_fwd_m: float = 0.22,
        length_m: float = 0.06,
        width_m: float = 0.035,
    ) -> dict:
        """Evaluate complete oriented 2D vehicle footprint against track boundaries (EVALUATION ONLY)."""
        s, lat_err, cx, cy, tang_h, proj_valid, branch_ambig = self.nearest_point_continuous(
            x, y, prev_s=prev_s, max_fwd_m=max_fwd_m, expected_heading=heading
        )
        half_w = 0.5 * self.width
        corners = self.vehicle_footprint_corners(x, y, heading, length_m=length_m, width_m=width_m)
        corner_errs: List[float] = []
        for kx, ky in corners:
            _, c_err, _, _, _, c_valid, _ = self.nearest_point_continuous(
                kx, ky, prev_s=s, max_back_m=0.12, max_fwd_m=0.14
            )
            if not c_valid:
                proj_valid = False
            corner_errs.append(c_err)

        max_left_err = max(corner_errs)   # + is left of centerline
        min_right_err = min(corner_errs)  # - is right of centerline
        left_clear = half_w - max_left_err
        right_clear = half_w + min_right_err
        min_clear = min(left_clear, right_clear)
        footprint_on = proj_valid and (min_clear >= 0.0)
        rear_on = proj_valid and (abs(lat_err) <= half_w)

        return {
            "s": s,
            "lat_err_m": lat_err,
            "tangent_heading": tang_h,
            "projection_valid": proj_valid,
            "branch_ambiguous": branch_ambig,
            "left_clearance_m": left_clear,
            "right_clearance_m": right_clear,
            "min_clearance_m": min_clear,
            "footprint_on_track": footprint_on,
            "rear_axle_on_track": rear_on,
        }

    def is_on_track(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Return True if (x, y) lies within lane half-width + margin (EVALUATION ONLY)."""
        _, lat_err, _, _, _ = self.nearest_point(x, y)
        return abs(lat_err) <= (self.width / 2.0 + margin)

    def _vertex_normal(self, i: int) -> Tuple[float, float]:
        """Unit normal at vertex i, averaged from adjacent segment normals.

        Avoids boundary artifacts at joins between straight and curved sections.
        """
        n = len(self.centerline)
        prev_i = (i - 1) % n
        next_i = (i + 1) % n

        # Left normals of segments entering and leaving vertex i
        h_prev = self._seg_headings[prev_i]  # segment from i-1 to i
        h_next = self._seg_headings[i]       # segment from i to i+1

        nx_prev = -math.sin(h_prev)
        ny_prev = math.cos(h_prev)
        nx_next = -math.sin(h_next)
        ny_next = math.cos(h_next)

        nx = nx_prev + nx_next
        ny = ny_prev + ny_next
        norm = math.hypot(nx, ny)
        if norm < 1e-12:
            # Segments are opposite; fall back to next segment normal
            return nx_next, ny_next
        return nx / norm, ny / norm

    def boundary_points(self, side: float) -> List[Tuple[float, float]]:
        """Return boundary polyline offset by side * width/2 from centerline.

        side = +1 -> outer boundary (left of heading), side = -1 -> inner.
        Uses vertex normals for smooth joins between straight and curved sections.
        """
        offset = side * (self.width / 2.0)
        pts: List[Tuple[float, float]] = []
        n = len(self.centerline)
        for i in range(n):
            x0, y0 = self.centerline[i]
            nx, ny = self._vertex_normal(i)
            pts.append((x0 + offset * nx, y0 + offset * ny))
        return pts


def build_centerline(
    straight_len: float = 2.0,
    curve_radius: float = 1.0,
    samples_per_curve: int = 60,
) -> List[Tuple[float, float]]:
    """Stadium centerline: two straights + two tangent semicircles (closed).

    Returns a closed polyline where the first point is NOT duplicated as the
    last point. No zero-length segments are produced.
    """
    if straight_len < 0:
        raise ValueError("straight_len must be non-negative")
    if curve_radius <= 0:
        raise ValueError("curve_radius must be positive")
    if samples_per_curve < 3:
        raise ValueError("samples_per_curve must be at least 3")

    L = straight_len
    R = curve_radius
    N = max(3, samples_per_curve)
    pts: List[Tuple[float, float]] = []

    # Top straight: (-L/2, R) -> (L/2, R)
    for i in range(N):
        t = i / (N - 1)
        pts.append((-L / 2.0 + t * L, R))

    # Right semicircle: center (L/2, 0), angle pi/2 -> -pi/2 (clockwise)
    # Start at i=1 to avoid duplicating the top-straight end point.
    for i in range(1, N + 1):
        ang = math.pi / 2.0 - math.pi * i / N
        pts.append((L / 2.0 + R * math.cos(ang), R * math.sin(ang)))

    # Bottom straight: (L/2, -R) -> (-L/2, -R)
    # Start at i=1 to avoid duplicating the right-semicircle end point.
    for i in range(1, N):
        t = i / (N - 1)
        pts.append((L / 2.0 - t * L, -R))

    # Left semicircle: center (-L/2, 0), angle -pi/2 -> pi/2
    # Start at i=1 and end at N-1 to avoid duplicating seam points and the
    # first top-straight point (loop is closed implicitly by Track).
    for i in range(1, N):
        ang = -math.pi / 2.0 + math.pi * i / N
        pts.append((-L / 2.0 + R * math.cos(ang), R * math.sin(ang)))

    # Remove any remaining consecutive duplicates
    deduped: List[Tuple[float, float]] = []
    for p in pts:
        if not deduped or p != deduped[-1]:
            deduped.append(p)

    # Ensure first point is not duplicated as last point (closed loop)
    if len(deduped) > 1 and deduped[-1] == deduped[0]:
        deduped.pop()

    return deduped


def make_track(
    width: float = 0.10,
    straight_len: float = 2.0,
    curve_radius: float = 1.0,
    samples_per_curve: int = 60,
) -> Track:
    centerline = build_centerline(straight_len, curve_radius, samples_per_curve)
    return Track(
        centerline=centerline,
        width=width,
        straight_len=straight_len,
        curve_radius=curve_radius,
    )