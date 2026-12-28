"""Independent multi-track library for the unified Ex4 simulator.

Preserves Board #1 (sim/board1_track.py) and its S13b baseline untouched while
providing additional independent, G1-continuous closed tracks for testing
perception and autonomous control:

- board1:    Board #1 physical track reconstruction (PROVISIONAL/ESTIMATED)
- generic:   Milestone 1 stadium track
- oval:      High-speed oval with long straights and wide turns
- technical: Technical hairpin & sweeper track (tight turns >= R_min)
- scurve:    Flowing S-curve & chicane track
- narrow:    Narrow-lane precision track (0.082 m lane width)
- dark_playmat: Placeholder reserved for future real dark-playmat evidence

Randomized tracks:
- Use generate_random_track(seed, ...) for deterministic randomized geometry.
- Identical seeds produce identical tracks; different seeds vary geometry.
- All generated tracks are valid closed loops respecting vehicle feasibility.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sim.board1_track import _arc_points, _line_points, make_board1_track
from sim.config import TRACK_CURVE_RADIUS_M, TRACK_SAMPLES_PER_CURVE, TRACK_STRAIGHT_LEN_M, TRACK_WIDTH_M
from sim.track import Track, make_track


@dataclass(frozen=True)
class TrackSpec:
    name: str
    description: str
    lane_width_m: float
    evidence_status: str
    available: bool = True


TRACK_SPECS: Dict[str, TrackSpec] = {
    "board1": TrackSpec(
        name="board1",
        description="Board #1 physical reconstruction (deep Omega-curve)",
        lane_width_m=0.105,
        evidence_status="ESTIMATED / PROVISIONAL (from demo2.mp4)",
    ),
    "oval": TrackSpec(
        name="oval",
        description="High-speed oval (long straights, wide turns)",
        lane_width_m=0.115,
        evidence_status="SYNTHETIC_TEST_TRACK",
    ),
    "technical": TrackSpec(
        name="technical",
        description="Technical hairpin & sweeper circuit",
        lane_width_m=0.105,
        evidence_status="SYNTHETIC_TEST_TRACK",
    ),
    "scurve": TrackSpec(
        name="scurve",
        description="Flowing S-curve & chicane circuit",
        lane_width_m=0.105,
        evidence_status="SYNTHETIC_TEST_TRACK",
    ),
    "narrow": TrackSpec(
        name="narrow",
        description="Narrow-lane precision track (8.2 cm lane)",
        lane_width_m=0.082,
        evidence_status="SYNTHETIC_TEST_TRACK",
    ),
    "dark_synthetic": TrackSpec(
        name="dark_synthetic",
        description="Synthetic dark-surface track (white dashes, red-white curbs; NOT physically calibrated)",
        lane_width_m=0.110,
        evidence_status="SYNTHETIC_DARK_TRACK_UNVERIFIED (inspired by demo1.mp4; no physical ruler/FPV)",
    ),
    "generic": TrackSpec(
        name="generic",
        description="Milestone 1 generic stadium track",
        lane_width_m=TRACK_WIDTH_M,
        evidence_status="SYNTHETIC_M1_PLACEHOLDER",
    ),
    "dark_playmat": TrackSpec(
        name="dark_playmat",
        description="Physical dark playmat (reserved — awaiting physical measurements & FPV)",
        lane_width_m=0.10,
        evidence_status="UNAVAILABLE_PENDING_EVIDENCE",
        available=False,
    ),
}


def list_tracks(include_unavailable: bool = False) -> List[str]:
    return [
        k for k, spec in TRACK_SPECS.items()
        if include_unavailable or spec.available
    ]


# ============================================================================
# Randomized track generation
# ============================================================================

def generate_random_track(
    seed: int,
    lane_width: float = 0.10,
    min_straight_m: float = 0.30,
    max_straight_m: float = 1.50,
    min_radius_m: float = 0.13,
    max_radius_m: float = 0.35,
    num_arc_pairs: int = 4,
) -> Track:
    """Generate a deterministic randomized closed-loop track.

    The track is built from alternating straight and arc segments, with all
    arcs turning the same direction (left). For closure:
    - Total arc sweep = 360 deg (heading returns to start)
    - Line i and line i + num_arc_pairs are equal (position closes)

    Args:
        seed: Explicit random seed. Identical seeds produce identical tracks.
        lane_width: Lane width in meters.
        min_straight_m: Minimum straight segment length.
        max_straight_m: Maximum straight segment length.
        min_radius_m: Minimum curve radius (must respect vehicle feasibility).
        max_radius_m: Maximum curve radius.
        num_arc_pairs: Number of (line, arc) pairs on each half of the track.
                       Total arcs = 2 * num_arc_pairs, each sweeping
                       360 / (2 * num_arc_pairs) degrees.

    Returns:
        A valid closed-loop Track.

    Raises:
        ValueError: If parameters cannot produce a valid track.
    """
    if lane_width <= 0:
        raise ValueError("lane_width must be positive")
    if min_straight_m <= 0 or max_straight_m <= min_straight_m:
        raise ValueError("need 0 < min_straight_m < max_straight_m")
    if min_radius_m <= 0 or max_radius_m <= min_radius_m:
        raise ValueError("need 0 < min_radius_m < max_radius_m")
    if num_arc_pairs < 2:
        raise ValueError("num_arc_pairs must be at least 2")

    rng = np.random.default_rng(seed)

    n_arcs = 2 * num_arc_pairs  # total arcs, must be even for closure
    sweep_deg = 360.0 / n_arcs  # each arc sweeps this many degrees
    sweep_rad = math.radians(sweep_deg)

    # Randomize straight lengths: first half determines second half for closure
    straight_lengths_half = [
        float(rng.uniform(min_straight_m, max_straight_m))
        for _ in range(num_arc_pairs)
    ]
    straight_lengths = straight_lengths_half + list(straight_lengths_half)

    # Randomize radii: first half determines second half for symmetry
    radii_half = [
        float(rng.uniform(min_radius_m, max_radius_m))
        for _ in range(num_arc_pairs)
    ]
    radii = radii_half + list(radii_half)

    # Build segment chain: alternate line, arc, line, arc, ...
    segments = []
    for i in range(n_arcs):
        segments.append(("line", straight_lengths[i]))
        segments.append(("arc", radii[i], sweep_deg))

    # Start position and heading chosen so the track is centered near origin
    start_pos = (0.0, 0.0)
    start_heading = 0.0

    pts = _build_chain(
        segments,
        start_pos=start_pos,
        start_heading=start_heading,
        samples_per_straight=28,
        samples_per_arc=44,
    )

    # Validate closure (position and heading)
    if len(pts) < 3:
        raise ValueError("generated track has fewer than 3 points")

    # Check the track closes (end point near start point)
    end_x, end_y = pts[-1]
    start_x, start_y = pts[0]
    closure_gap = math.hypot(end_x - start_x, end_y - start_y)
    if closure_gap > 5e-2:
        raise ValueError(
            f"generated track does not close: endpoint gap = {closure_gap:.6f} m"
        )
    # Force exact closure by replacing last point with first point,
    # offset by a tiny amount to avoid zero-length wraparound segment.
    if closure_gap > 1e-9:
        pts[-1] = (start_x + 1e-6, start_y)

    # Deduplicate consecutive duplicates after force-closure to avoid
    # zero-length segments, but keep the closure point (last == first).
    deduped: List[Tuple[float, float]] = []
    for p in pts:
        if not deduped or math.hypot(p[0] - deduped[-1][0], p[1] - deduped[-1][1]) > 1e-9:
            deduped.append(p)
    # Don't pop the last point just because it equals the first (closure).
    # Only ensure we have at least 3 distinct points.
    if len(deduped) > 1 and math.hypot(
        deduped[-1][0] - deduped[-2][0], deduped[-1][1] - deduped[-2][1]
    ) <= 1e-9:
        deduped.pop()
    pts = deduped

    if len(pts) < 3:
        raise ValueError("generated track has fewer than 3 points after dedup")

    return Track(
        centerline=pts,
        width=lane_width,
        straight_len=float(np.mean(straight_lengths)),
        curve_radius=float(np.mean(radii)),
    )


def generate_random_tracks(
    seeds: list[int],
    lane_width: float = 0.10,
    **kwargs,
) -> dict[int, Track]:
    """Generate multiple random tracks, keyed by seed.

    Args:
        seeds: List of integer seeds.
        lane_width: Lane width in meters.
        **kwargs: Additional args passed to generate_random_track.

    Returns:
        Dict mapping seed -> Track.
    """
    return {s: generate_random_track(s, lane_width=lane_width, **kwargs) for s in seeds}


# --------------------------------------------------------------------------
# Existing helpers (unchanged)
# --------------------------------------------------------------------------

def _dedupe_closed(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    deduped: List[Tuple[float, float]] = []
    for p in pts:
        if not deduped or math.hypot(p[0] - deduped[-1][0], p[1] - deduped[-1][1]) > 1e-9:
            deduped.append(p)
    if len(deduped) > 1 and math.hypot(
        deduped[-1][0] - deduped[0][0], deduped[-1][1] - deduped[0][1]
    ) <= 1e-9:
        deduped.pop()
    return deduped


def _build_chain(
    segments: List[Tuple],
    start_pos: Tuple[float, float] = (0.0, 0.0),
    start_heading: float = 0.0,
    samples_per_straight: int = 28,
    samples_per_arc: int = 44,
) -> List[Tuple[float, float]]:
    """Build a closed G1-continuous polyline from ('line', len) and ('arc', R, deg) ops."""
    pts: List[Tuple[float, float]] = []
    pos = start_pos
    heading = start_heading
    for seg in segments:
        kind = seg[0]
        if kind == "line":
            length = float(seg[1])
            n_s = max(2, int(round(samples_per_straight * max(0.3, length / 0.35))))
            line_pts, pos = _line_points(pos, heading, length, n_s)
            pts.extend(line_pts)
        elif kind == "arc":
            radius, sweep_deg = float(seg[1]), float(seg[2])
            sweep_rad = math.radians(sweep_deg)
            n_a = max(12, int(round(samples_per_arc * abs(sweep_deg) / 90.0)))
            arc_pts, pos, heading = _arc_points(pos, heading, radius, sweep_rad, n_a)
            pts.extend(arc_pts)
        else:
            raise ValueError(f"Unknown segment kind: {kind}")
    return _dedupe_closed(pts)


def make_oval_track(width: float = 0.115) -> Track:
    """High-speed oval: two 0.78 m straights + two wide 0.28 m radius turns."""
    pts = _build_chain(
        [
            ("line", 0.78),
            ("arc", 0.28, 180.0),
            ("line", 0.78),
            ("arc", 0.28, 180.0),
        ],
        start_pos=(-0.39, -0.28),
        start_heading=0.0,
    )
    return Track(centerline=pts, width=width, straight_len=0.78, curve_radius=0.28)


def make_technical_track(width: float = 0.105) -> Track:
    """Technical circuit with tight 0.145 m hairpin, chicane, and fast back straight.

    Analytically closed (dx=0, dy=0, dheading=360 deg).
    """
    # Bottom straight (+x, 0.50m) -> hairpin entry (90L R=0.14) -> stem (0.12m)
    # -> tight 180R hairpin (R=0.145) -> stem (0.12m) -> exit (90L R=0.14)
    # -> short straight (0.10m) -> right turn 90L (R=0.16) -> right straight (0.28m)
    # -> top-right 90L (R=0.16) -> long top straight (1.16m) -> top-left 90L (R=0.16)
    # -> left straight (0.28m) -> bottom-left 90L (R=0.16)
    # Check x-span: bottom total = 0.50 + 0.14 + 0.29 + 0.14 + 0.10 = 1.17? Wait:
    # 0.50 + 0.14 + 2*0.145 + 0.14 + 0.09 = 1.16 m -> matches top straight 1.16 m!
    pts = _build_chain(
        [
            ("line", 0.50),
            ("arc", 0.14, 90.0),
            ("line", 0.12),
            ("arc", 0.145, -180.0),
            ("line", 0.12),
            ("arc", 0.14, 90.0),
            ("line", 0.09),
            ("arc", 0.16, 90.0),
            ("line", 0.30),
            ("arc", 0.16, 90.0),
            ("line", 1.16),
            ("arc", 0.16, 90.0),
            ("line", 0.30),
            ("arc", 0.16, 90.0),
        ],
        start_pos=(-0.58, -0.31),
        start_heading=0.0,
    )
    return Track(centerline=pts, width=width, straight_len=0.0, curve_radius=0.0)


def make_scurve_track(width: float = 0.105) -> Track:
    """Flowing S-curve & chicane circuit (two symmetric chicanes on straights).

    Analytically closed: symmetric left-right-right-left S-bend returns to y=0
    with dx = 4 * R * sin(45 deg) = 4 * 0.18 * 0.70710678 = 0.509117 m.
    """
    r_s = 0.18
    ang = 45.0
    dx_s = 4.0 * r_s * math.sin(math.radians(ang))
    straight_pad = 0.24
    pts = _build_chain(
        [
            ("line", straight_pad),
            ("arc", r_s, +ang),
            ("arc", r_s, -2.0 * ang),
            ("arc", r_s, +ang),
            ("line", straight_pad),
            ("arc", 0.22, 180.0),
            ("line", straight_pad),
            ("arc", r_s, +ang),
            ("arc", r_s, -2.0 * ang),
            ("arc", r_s, +ang),
            ("line", straight_pad),
            ("arc", 0.22, 180.0),
        ],
        start_pos=(-(0.5 * dx_s + straight_pad), -0.22),
        start_heading=0.0,
    )
    return Track(centerline=pts, width=width, straight_len=0.0, curve_radius=0.0)


def make_narrow_track(width: float = 0.082) -> Track:
    """Narrow-lane precision track (8.2 cm lane) with Board #1-like challenge."""
    return make_board1_track(width=width)


def make_dark_synthetic_track(width: float = 0.110) -> Track:
    """Synthetic dark-surface test track (white dashes, red-white curbs).

    NOTE: Inspired by the visual style of demo1.mp4 (straights, hairpin, S-bend),
    but dimensions are SYNTHETIC/UNVERIFIED — do NOT treat as physical calibration.
    """
    return make_scurve_track(width=width)


def get_track(name: str) -> Track:
    """Instantiate a registered track by name."""
    key = name.lower().strip()
    if key == "board1":
        return make_board1_track()
    if key == "oval":
        return make_oval_track()
    if key == "technical":
        return make_technical_track()
    if key == "scurve":
        return make_scurve_track()
    if key == "narrow":
        return make_narrow_track()
    if key == "dark_synthetic":
        return make_dark_synthetic_track()
    if key == "generic":
        return make_track(
            width=TRACK_WIDTH_M,
            straight_len=TRACK_STRAIGHT_LEN_M,
            curve_radius=TRACK_CURVE_RADIUS_M,
            samples_per_curve=TRACK_SAMPLES_PER_CURVE,
        )
    if key == "dark_playmat":
        raise NotImplementedError(
            "dark_playmat geometry is reserved pending physical photos/measurements."
        )
    raise ValueError(f"Unknown track '{name}'. Available: {list_tracks()}")
