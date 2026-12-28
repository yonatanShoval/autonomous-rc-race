"""Board #1 physical track geometry (reconstructed from demo2.mp4).

Represents the actual physical Board #1 track: light off-white/cream board
with solid dark boundaries, dashed dark centerline, rounded perimeter corners,
and a deep central Omega/U-shaped curve intruding upward from the bottom
straight into the interior of the board.

EVIDENCE STATUS (all dimensions in meters):
- MEASURED:      NONE YET (no physical ruler/tape measurement supplied)
- ESTIMATED:     Proportions inferred from oblique video demo2.mp4
- PROVISIONAL:   Values sized/kept configurable pending physical measurement
- S13b_REPORTED: Prior hardware report; applicability unconfirmed

Note: Because the right edge of Board #1 is slightly cropped in demo2.mp4,
overall board length and exact right-side margins remain ESTIMATED/PROVISIONAL.

Track centerline traversal (counter-clockwise, starting on bottom straight left
of the central Omega curve, heading east/+x):
  1. Bottom straight (left portion) -> Omega entry
  2. Omega entry arc (90 deg left turn, heading north/+y)
  3. Omega left stem (straight north/+y)
  4. Omega top horseshoe arch (180 deg right turn, heading south/-y)
  5. Omega right stem (straight south/-y)
  6. Omega exit arc (90 deg left turn, heading east/+x)
  7. Bottom straight (right portion) -> bottom-right corner
  8. Bottom-right corner arc (90 deg left turn, heading north/+y)
  9. Right straight (bottom to top)
 10. Top-right corner arc (90 deg left turn, heading west/-x)
 11. Top straight (right to left)
 12. Top-left corner arc (90 deg left turn, heading south/-y)
 13. Left straight (top to bottom)
 14. Bottom-left corner arc (90 deg left turn, heading east/+x back to start)

All arc-to-line junctions are analytically G1 tangent-continuous and close
exactly back onto the start point.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from sim.config import (
    BOARD1_CORNER_RADIUS_M,
    BOARD1_INSET_M,
    BOARD1_LANE_WIDTH_M,
    BOARD1_LENGTH_M,
    BOARD1_SAMPLES_PER_ARC,
    BOARD1_SAMPLES_PER_STRAIGHT,
    BOARD1_S_CURVE_CONNECT_M,
    BOARD1_S_CURVE_ENTRY_RADIUS_M,
    BOARD1_S_CURVE_OFFSET_X_M,
    BOARD1_S_CURVE_RADIUS_M,
    BOARD1_S_CURVE_STEM_LEN_M,
    BOARD1_S_CURVE_SWEEP_DEG,
    BOARD1_WIDTH_M,
)
from sim.track import Track


# =============================================================================
# Geometry helpers
# =============================================================================

def _left_normal(heading: float) -> Tuple[float, float]:
    """Unit left normal of a heading vector."""
    return (-math.sin(heading), math.cos(heading))


def _line_points(
    start: Tuple[float, float],
    heading: float,
    length: float,
    samples: int,
) -> Tuple[List[Tuple[float, float]], Tuple[float, float]]:
    """Generate points along a straight segment (excluding final point)."""
    samples = max(1, samples)
    pts: List[Tuple[float, float]] = []
    cos_h = math.cos(heading)
    sin_h = math.sin(heading)
    for i in range(samples):
        t = i / samples
        pts.append((start[0] + t * length * cos_h, start[1] + t * length * sin_h))
    end_pos = (start[0] + length * cos_h, start[1] + length * sin_h)
    return pts, end_pos


def _arc_points(
    start: Tuple[float, float],
    start_heading: float,
    radius: float,
    sweep_rad: float,
    samples: int,
) -> Tuple[List[Tuple[float, float]], Tuple[float, float], float]:
    """Generate points along a circular arc tangent to start_heading.

    Positive sweep_rad = left turn (CCW); negative sweep_rad = right turn (CW).
    Returns (pts_excluding_end, end_pos, end_heading).
    """
    samples = max(4, samples)
    ln_x, ln_y = _left_normal(start_heading)

    if sweep_rad >= 0:
        cx = start[0] + radius * ln_x
        cy = start[1] + radius * ln_y
    else:
        cx = start[0] - radius * ln_x
        cy = start[1] - radius * ln_y

    start_angle = math.atan2(start[1] - cy, start[0] - cx)
    end_angle = start_angle + sweep_rad

    pts: List[Tuple[float, float]] = []
    for i in range(samples):
        t = i / samples
        ang = start_angle + t * (end_angle - start_angle)
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))

    end_pos = (cx + radius * math.cos(end_angle), cy + radius * math.sin(end_angle))
    end_heading = start_heading + sweep_rad
    return pts, end_pos, end_heading


# =============================================================================
# Board #1 centerline builder
# =============================================================================

def build_board1_centerline(
    lane_width: float = BOARD1_LANE_WIDTH_M,
    board_length: float = BOARD1_LENGTH_M,
    board_width: float = BOARD1_WIDTH_M,
    inset: float = BOARD1_INSET_M,
    corner_radius: float = BOARD1_CORNER_RADIUS_M,
    s_curve_radius: float = BOARD1_S_CURVE_RADIUS_M,
    s_curve_entry_radius: Optional[float] = None,
    s_curve_stem_len: Optional[float] = None,
    s_curve_offset_x: Optional[float] = None,
    s_curve_sweep_deg: float = BOARD1_S_CURVE_SWEEP_DEG,
    s_curve_connect_m: float = BOARD1_S_CURVE_CONNECT_M,
    samples_per_straight: int = BOARD1_SAMPLES_PER_STRAIGHT,
    samples_per_arc: int = BOARD1_SAMPLES_PER_ARC,
) -> List[Tuple[float, float]]:
    """Build the Board #1 centerline as a closed, G1-continuous polyline.

    Legacy parameters ``s_curve_sweep_deg`` and ``s_curve_connect_m`` are
    accepted for backward compatibility; when ``s_curve_stem_len`` is omitted,
    it defaults to ``BOARD1_S_CURVE_STEM_LEN_M``.
    """
    if lane_width <= 0:
        raise ValueError("lane_width must be positive")
    if board_length <= 2 * inset or board_width <= 2 * inset:
        raise ValueError("board dimensions must exceed 2 * inset")

    r_arch = s_curve_radius
    r_entry = BOARD1_S_CURVE_ENTRY_RADIUS_M if s_curve_entry_radius is None else s_curve_entry_radius
    stem_len = BOARD1_S_CURVE_STEM_LEN_M if s_curve_stem_len is None else s_curve_stem_len
    bump_offset_x = BOARD1_S_CURVE_OFFSET_X_M if s_curve_offset_x is None else s_curve_offset_x

    half_l = board_length / 2.0
    half_w = board_width / 2.0
    cx_min = -half_l + inset
    cx_max = half_l - inset
    cy_min = -half_w + inset
    cy_max = half_w - inset

    # Clamp corner radius safely if custom tiny board dimensions are supplied
    max_corner = min((cx_max - cx_min) * 0.45, (cy_max - cy_min) * 0.45)
    r_corner = min(corner_radius, max_corner)

    # Clamp Omega-curve dimensions gracefully if caller passes unusual sizes
    inner_span_x = (cx_max - cx_min) - 2.0 * r_corner
    bump_half_w = r_entry + r_arch
    if 2.0 * bump_half_w > inner_span_x - 0.02:
        scale = max(0.2, (inner_span_x - 0.02) / (2.0 * bump_half_w))
        r_entry *= scale
        r_arch *= scale
        bump_half_w = r_entry + r_arch

    # Position bump center along x inside valid bottom straight range
    x_left_corner_end = cx_min + r_corner
    x_right_corner_start = cx_max - r_corner
    bump_cx_min = x_left_corner_end + bump_half_w + 0.01
    bump_cx_max = x_right_corner_start - bump_half_w - 0.01
    if bump_cx_min > bump_cx_max:
        bump_cx = 0.5 * (x_left_corner_end + x_right_corner_start)
    else:
        bump_cx = max(bump_cx_min, min(bump_cx_max, bump_offset_x))

    # Cap stem length so top of Omega arch clears top straight by at least lane_width * 1.4
    max_peak_y = cy_max - lane_width * 1.4
    available_stem = max_peak_y - (cy_min + r_entry + r_arch)
    stem_len = max(0.0, min(stem_len, available_stem))

    pts: List[Tuple[float, float]] = []
    pos: Tuple[float, float] = (x_left_corner_end, cy_min)
    heading = 0.0  # east (+x)

    # 1. Bottom straight (left portion) -> Omega entry
    seg_len = (bump_cx - bump_half_w) - pos[0]
    if seg_len > 1e-9:
        line_pts, pos = _line_points(pos, heading, seg_len, samples_per_straight)
        pts.extend(line_pts)

    # 2. Omega entry arc: 90 deg left turn (east -> north)
    arc_pts, pos, heading = _arc_points(pos, heading, r_entry, math.pi / 2.0, samples_per_arc)
    pts.extend(arc_pts)

    # 3. Omega left vertical stem (north)
    if stem_len > 1e-9:
        line_pts, pos = _line_points(pos, heading, stem_len, max(4, samples_per_straight // 2))
        pts.extend(line_pts)

    # 4. Omega horseshoe arch: 180 deg right turn (north -> south)
    arc_pts, pos, heading = _arc_points(pos, heading, r_arch, -math.pi, samples_per_arc * 2)
    pts.extend(arc_pts)

    # 5. Omega right vertical stem (south)
    if stem_len > 1e-9:
        line_pts, pos = _line_points(pos, heading, stem_len, max(4, samples_per_straight // 2))
        pts.extend(line_pts)

    # 6. Omega exit arc: 90 deg left turn (south -> east)
    arc_pts, pos, heading = _arc_points(pos, heading, r_entry, math.pi / 2.0, samples_per_arc)
    pts.extend(arc_pts)

    # 7. Bottom straight (right portion) -> bottom-right corner
    seg_len = x_right_corner_start - pos[0]
    if seg_len > 1e-9:
        line_pts, pos = _line_points(pos, heading, seg_len, samples_per_straight)
        pts.extend(line_pts)

    # 8. Bottom-right corner: 90 deg left turn (east -> north)
    arc_pts, pos, heading = _arc_points(pos, heading, r_corner, math.pi / 2.0, samples_per_arc)
    pts.extend(arc_pts)

    # 9. Right straight (north)
    seg_len = (cy_max - cy_min) - 2.0 * r_corner
    if seg_len > 1e-9:
        line_pts, pos = _line_points(pos, heading, seg_len, samples_per_straight)
        pts.extend(line_pts)

    # 10. Top-right corner: 90 deg left turn (north -> west)
    arc_pts, pos, heading = _arc_points(pos, heading, r_corner, math.pi / 2.0, samples_per_arc)
    pts.extend(arc_pts)

    # 11. Top straight (west)
    seg_len = (cx_max - cx_min) - 2.0 * r_corner
    if seg_len > 1e-9:
        line_pts, pos = _line_points(pos, heading, seg_len, samples_per_straight)
        pts.extend(line_pts)

    # 12. Top-left corner: 90 deg left turn (west -> south)
    arc_pts, pos, heading = _arc_points(pos, heading, r_corner, math.pi / 2.0, samples_per_arc)
    pts.extend(arc_pts)

    # 13. Left straight (south)
    seg_len = (cy_max - cy_min) - 2.0 * r_corner
    if seg_len > 1e-9:
        line_pts, pos = _line_points(pos, heading, seg_len, samples_per_straight)
        pts.extend(line_pts)

    # 14. Bottom-left corner: 90 deg left turn (south -> east, closes loop)
    arc_pts, pos, heading = _arc_points(pos, heading, r_corner, math.pi / 2.0, samples_per_arc)
    pts.extend(arc_pts)

    # Deduplicate consecutive near-identical points (keep loop open: first != last)
    deduped: List[Tuple[float, float]] = []
    for p in pts:
        if not deduped or math.hypot(p[0] - deduped[-1][0], p[1] - deduped[-1][1]) > 1e-9:
            deduped.append(p)
    if len(deduped) > 1 and math.hypot(
        deduped[-1][0] - deduped[0][0], deduped[-1][1] - deduped[0][1]
    ) <= 1e-9:
        deduped.pop()

    return deduped


def make_board1_track(
    width: float = BOARD1_LANE_WIDTH_M,
    **kwargs,
) -> Track:
    """Create a Track representing Board #1 (CCW, Omega central curve)."""
    centerline = build_board1_centerline(lane_width=width, **kwargs)
    return Track(
        centerline=centerline,
        width=width,
        straight_len=0.0,
        curve_radius=0.0,
    )


def build_board1_reversed_track(
    width: float = BOARD1_LANE_WIDTH_M,
    **kwargs,
) -> Track:
    """Create a Board #1 Track traversed in the opposite direction (CW)."""
    cl = list(reversed(build_board1_centerline(lane_width=width, **kwargs)))
    return Track(centerline=cl, width=width, straight_len=0.0, curve_radius=0.0)


def board1_metadata() -> dict:
    """Return physical board dimensions and evidence labels for rendering/docs."""
    return {
        "name": "Board #1",
        "evidence_status": "ESTIMATED / PROVISIONAL (from demo2.mp4; right edge cropped)",
        "board_length_m": BOARD1_LENGTH_M,
        "board_width_m": BOARD1_WIDTH_M,
        "lane_width_m": BOARD1_LANE_WIDTH_M,
        "inset_m": BOARD1_INSET_M,
        "corner_radius_m": BOARD1_CORNER_RADIUS_M,
        "s_curve_radius_m": BOARD1_S_CURVE_RADIUS_M,
        "s_curve_entry_radius_m": BOARD1_S_CURVE_ENTRY_RADIUS_M,
        "s_curve_stem_len_m": BOARD1_S_CURVE_STEM_LEN_M,
    }


# =============================================================================
# Geometry validation
# =============================================================================

def validate_centerline_continuity(
    centerline: List[Tuple[float, float]],
    tolerance: float = 1e-6,
) -> List[str]:
    """Check centerline for geometric validity (empty list = valid)."""
    issues: List[str] = []

    if len(centerline) < 3:
        issues.append("centerline has fewer than 3 points")
        return issues

    n = len(centerline)
    for i in range(n):
        x0, y0 = centerline[i]
        x1, y1 = centerline[(i + 1) % n]
        length = math.hypot(x1 - x0, y1 - y0)
        if length <= 1e-12:
            if length > 0.0:
                issues.append(f"near-zero segment ({length:.2e} m) at index {i}")
            continue
        if length < tolerance:
            issues.append(f"extremely short segment ({length:.2e} m) at index {i}")

    x0, y0 = centerline[0]
    x1, y1 = centerline[-1]
    closure_gap = math.hypot(x1 - x0, y1 - y0)
    if closure_gap > 0.01:
        issues.append(
            f"centerline not closed: endpoint gap = {closure_gap:.6f} m "
            f"(> 1 cm tolerance)"
        )

    return issues


def validate_boundary_consistency(
    track: Track,
    tolerance: float = 1e-6,
) -> List[str]:
    """Check that inner and outer boundaries maintain track width."""
    issues: List[str] = []

    inner = track.boundary_points(-1.0)
    outer = track.boundary_points(+1.0)

    if len(inner) != len(outer):
        issues.append(
            f"boundary point count mismatch: inner={len(inner)}, outer={len(outer)}"
        )
        return issues

    for i in range(len(inner)):
        ix, iy = inner[i]
        ox, oy = outer[i]
        offset_dist = math.hypot(ox - ix, oy - iy)
        if abs(offset_dist - track.width) > tolerance * 10:
            issues.append(
                f"boundary offset at index {i} is {offset_dist:.6f} m, "
                f"expected ~{track.width} m"
            )

    return issues


def compute_centerline_length(centerline: List[Tuple[float, float]]) -> float:
    """Compute total length of a closed centerline polyline."""
    total = 0.0
    n = len(centerline)
    for i in range(n):
        x0, y0 = centerline[i]
        x1, y1 = centerline[(i + 1) % n]
        total += math.hypot(x1 - x0, y1 - y0)
    return total
