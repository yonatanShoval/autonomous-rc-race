"""Visual rendering layer for the unified Ex4 RC simulator (zero physics/control).

Renders:
- Realistic top-down Board #1 environment (wood/laminate floor planks, soft
  foamboard drop shadow, off-white/pink/clean surface, solid boundaries,
  dashed centerline, start/finish gate, driven trajectory trail).
- Detailed 4-wheel RC car sprite proportioned to S13b hardware (4.4 cm
  wheelbase, ~3.0 cm track width), with articulated front wheels rotating to
  vehicle.state.steer_angle (+/-19 deg), rear tires, chassis shell, rear wing,
  front FPV camera module, and subtle S13b purple underglow LED.
- Unified window composer supporting FPV+PiP, Top-Down+PiP, and Split-Screen
  layouts with clean, non-cluttered telemetry.

IMPORTANT: This module is strictly visual. It reads VehicleState, Track, and
display metadata only for rendering and NEVER feeds anything back into
perception or control.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sim.config import (
    BOARD1_BOUNDARY_LINE_WIDTH_M,
    BOARD1_DASH_GAP_M,
    BOARD1_DASH_LENGTH_M,
    BOARD1_DASH_WIDTH_M,
    BOARD1_LENGTH_M,
    BOARD1_WIDTH_M,
    WHEELBASE_M,
)
from sim.track import Track
from sim.vehicle import Vehicle

_TOPDOWN_THEMES: Dict[str, dict] = {
    "white_board1": {
        "floor_bgr": (108, 114, 120),
        "plank_seam_bgr": (92, 98, 104),
        "board_bgr": (224, 226, 228),
        "board_edge_bgr": (176, 179, 184),
        "boundary_bgr": (28, 28, 30),
        "dash_bgr": (38, 38, 42),
    },
    "pink_real": {
        "floor_bgr": (110, 112, 116),
        "plank_seam_bgr": (94, 96, 100),
        "board_bgr": (132, 112, 178),
        "board_edge_bgr": (104, 88, 136),
        "boundary_bgr": (26, 24, 28),
        "dash_bgr": (32, 30, 34),
    },
    "clean": {
        "floor_bgr": (128, 128, 128),
        "plank_seam_bgr": (118, 118, 118),
        "board_bgr": (240, 240, 240),
        "board_edge_bgr": (195, 195, 195),
        "boundary_bgr": (18, 18, 18),
        "dash_bgr": (26, 26, 26),
    },
    "dark_mat": {
        "floor_bgr": (108, 114, 120),
        "plank_seam_bgr": (92, 98, 104),
        "board_bgr": (42, 44, 46),
        "board_edge_bgr": (64, 66, 70),
        "boundary_bgr": (232, 234, 238),
        "curb_red_bgr": (42, 40, 205),
        "dash_bgr": (238, 240, 242),
    },
}


def _rot_pts(
    cx: float, cy: float, angle: float, local_pts: List[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    c, s = math.cos(angle), math.sin(angle)
    return [(cx + px * c - py * s, cy + px * s + py * c) for px, py in local_pts]


def draw_rc_car_topdown(
    canvas: np.ndarray,
    vehicle: Vehicle,
    world_to_px,
    px_per_m: float,
    show_heading_ray: bool = True,
) -> None:
    """Draw a realistically proportioned S13b RC car with articulated front wheels."""
    vx, vy = vehicle.state.x, vehicle.state.y
    vh = vehicle.state.heading
    steer = vehicle.state.steer_angle

    # S13b hardware dimensions (m): wheelbase 0.044, width ~0.030
    wb = WHEELBASE_M
    half_l = max(0.030, wb * 0.72)
    half_w = max(0.015, wb * 0.34)
    axle_f = +0.5 * wb
    axle_r = -0.5 * wb
    track_hw = half_w * 0.96

    def to_poly(pts_w: List[Tuple[float, float]]) -> np.ndarray:
        return np.array([world_to_px(wx, wy) for wx, wy in pts_w], dtype=np.int32)

    # 1. Soft ground shadow + subtle S13b purple underglow LED
    sh_off = 0.004
    shadow_local = [
        (half_l * 1.05, half_w * 1.10),
        (half_l * 1.05, -half_w * 1.10),
        (-half_l * 1.05, -half_w * 1.10),
        (-half_l * 1.05, half_w * 1.10),
    ]
    sh_world = _rot_pts(vx + sh_off, vy - sh_off, vh, shadow_local)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [to_poly(sh_world)], (30, 30, 34))
    # Subtle purple/blue underglow halo under rear/mid chassis (observed in demo2 & S13b)
    glow_px = world_to_px(vx, vy)
    glow_r = max(5, int(round(half_l * 0.85 * px_per_m)))
    cv2.circle(overlay, glow_px, glow_r, (215, 70, 145), -1)
    cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)

    # 2. Four wheels (front two articulated by vehicle.state.steer_angle)
    wheel_hl = max(0.0075, wb * 0.19)
    wheel_hw = max(0.0038, wb * 0.095)
    wheel_local = [
        (wheel_hl, wheel_hw),
        (wheel_hl, -wheel_hw),
        (-wheel_hl, -wheel_hw),
        (-wheel_hl, wheel_hw),
    ]
    wheel_mounts = [
        (axle_r, +track_hw, 0.0),
        (axle_r, -track_hw, 0.0),
        (axle_f, +track_hw, steer),
        (axle_f, -track_hw, steer),
    ]
    c_h, s_h = math.cos(vh), math.sin(vh)
    for lx, ly, w_ang in wheel_mounts:
        wx = vx + lx * c_h - ly * s_h
        wy = vy + lx * s_h + ly * c_h
        w_pts = _rot_pts(wx, wy, vh + w_ang, wheel_local)
        cv2.fillPoly(canvas, [to_poly(w_pts)], (24, 24, 26))
        cv2.polylines(canvas, [to_poly(w_pts)], True, (75, 75, 80), 1, cv2.LINE_AA)

    # 3. Main RC body shell (tapered nose, racing livery stripe)
    body_local = [
        (half_l * 0.96, half_w * 0.58),
        (half_l * 0.35, half_w * 0.88),
        (-half_l * 0.88, half_w * 0.88),
        (-half_l * 0.96, half_w * 0.65),
        (-half_l * 0.96, -half_w * 0.65),
        (-half_l * 0.88, -half_w * 0.88),
        (half_l * 0.35, -half_w * 0.88),
        (half_l * 0.96, -half_w * 0.58),
    ]
    body_w = _rot_pts(vx, vy, vh, body_local)
    cv2.fillPoly(canvas, [to_poly(body_w)], (185, 95, 28))  # metallic cobalt-blue BGR
    cv2.polylines(canvas, [to_poly(body_w)], True, (240, 210, 170), 1, cv2.LINE_AA)

    # Windshield / cockpit canopy
    canopy_local = [
        (half_l * 0.42, half_w * 0.50),
        (-half_l * 0.25, half_w * 0.56),
        (-half_l * 0.25, -half_w * 0.56),
        (half_l * 0.42, -half_w * 0.50),
    ]
    cv2.fillPoly(canvas, [to_poly(_rot_pts(vx, vy, vh, canopy_local))], (38, 42, 48))

    # Rear wing / spoiler
    wing_local = [
        (-half_l * 0.78, half_w * 0.95),
        (-half_l * 1.02, half_w * 0.95),
        (-half_l * 1.02, -half_w * 0.95),
        (-half_l * 0.78, -half_w * 0.95),
    ]
    cv2.fillPoly(canvas, [to_poly(_rot_pts(vx, vy, vh, wing_local))], (32, 32, 36))

    # Onboard FPV camera module & lens (front-top mount)
    cam_w = world_to_px(vx + (half_l * 0.58) * c_h, vy + (half_l * 0.58) * s_h)
    lens_r = max(2, int(round(0.0055 * px_per_m)))
    cv2.circle(canvas, cam_w, lens_r + 1, (25, 25, 28), -1, cv2.LINE_AA)
    cv2.circle(canvas, cam_w, max(1, lens_r - 1), (0, 195, 255), -1, cv2.LINE_AA)

    if show_heading_ray:
        p0 = world_to_px(vx + half_l * c_h, vy + half_l * s_h)
        p1 = world_to_px(vx + (half_l + 0.045) * c_h, vy + (half_l + 0.045) * s_h)
        cv2.line(canvas, p0, p1, (0, 235, 255), 2, cv2.LINE_AA)


def render_topdown_view(
    track: Track,
    vehicle: Vehicle,
    trail_xy: List[Tuple[float, float]],
    width_px: int,
    height_px: int,
    theme_name: str = "white_board1",
    follow_car: bool = False,
) -> np.ndarray:
    """Render a realistic overhead view of Board #1 / generic track + RC car."""
    w = max(120, int(width_px))
    h = max(120, int(height_px))
    theme = _TOPDOWN_THEMES.get(theme_name, _TOPDOWN_THEMES["white_board1"])

    canvas = np.full((h, w, 3), theme["floor_bgr"], dtype=np.uint8)

    xs = [p[0] for p in track.centerline]
    ys = [p[1] for p in track.centerline]
    pad_m = max(0.085, track.width * 0.85)
    bx0, bx1 = min(xs) - pad_m, max(xs) + pad_m
    by0, by1 = min(ys) - pad_m, max(ys) + pad_m
    if track.straight_len == 0.0:
        cx_b = 0.5 * (bx0 + bx1)
        cy_b = 0.5 * (by0 + by1)
        bw = max(bx1 - bx0, BOARD1_LENGTH_M)
        bh = max(by1 - by0, BOARD1_WIDTH_M)
        bx0, bx1 = cx_b - bw / 2.0, cx_b + bw / 2.0
        by0, by1 = cy_b - bh / 2.0, cy_b + bh / 2.0

    if follow_car:
        cam_x, cam_y = vehicle.state.x, vehicle.state.y
        px_per_m = min(w, h) / 0.80
    else:
        cam_x = 0.5 * (bx0 + bx1)
        cam_y = 0.5 * (by0 + by1)
        margin_px = 36
        px_per_m = min(
            (w - 2 * margin_px) / max(0.1, bx1 - bx0),
            (h - 2 * margin_px) / max(0.1, by1 - by0),
        )

    def world_to_px(wx: float, wy: float) -> Tuple[int, int]:
        return (
            int(round(w * 0.5 + (wx - cam_x) * px_per_m)),
            int(round(h * 0.5 - (wy - cam_y) * px_per_m)),
        )

    # Wood-plank classroom floor background
    plank_px = max(16, int(round(0.14 * px_per_m)))
    for idx_p, py in enumerate(range(0, h, plank_px)):
        cv2.line(canvas, (0, py), (w - 1, py), theme["plank_seam_bgr"], 1)
        jx = ((idx_p * 173) % max(40, int(0.42 * px_per_m)))
        while jx < w:
            cv2.line(canvas, (jx, py), (jx, min(h - 1, py + plank_px)), theme["plank_seam_bgr"], 1)
            jx += max(50, int(0.50 * px_per_m))

    # Board drop shadow + physical board surface
    p_tl = world_to_px(bx0, by1)
    p_br = world_to_px(bx1, by0)
    sh_px = max(4, int(round(0.014 * px_per_m)))
    cv2.rectangle(
        canvas,
        (p_tl[0] + sh_px, p_tl[1] + sh_px),
        (p_br[0] + sh_px, p_br[1] + sh_px),
        tuple(max(0, c - 36) for c in theme["floor_bgr"]),
        -1,
    )
    cv2.rectangle(canvas, p_tl, p_br, theme["board_bgr"], -1)
    cv2.rectangle(canvas, p_tl, p_br, theme["board_edge_bgr"], max(2, int(round(0.005 * px_per_m))))

    # Solid lane boundaries (with red-white alternating curbs if dark_mat)
    b_thick = max(2, int(round(BOARD1_BOUNDARY_LINE_WIDTH_M * px_per_m)))
    for side in (-1.0, +1.0):
        b_pts = track.boundary_points(side)
        pts = np.array([world_to_px(*p) for p in b_pts], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], True, theme["boundary_bgr"], b_thick, cv2.LINE_AA)
            if "curb_red_bgr" in theme:
                acc_c = 0.0
                for ci in range(len(b_pts)):
                    p0, p1 = b_pts[ci], b_pts[(ci + 1) % len(b_pts)]
                    d_c = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    if (acc_c % 0.064) < 0.032:
                        cv2.line(canvas, world_to_px(*p0), world_to_px(*p1), theme["curb_red_bgr"], b_thick, cv2.LINE_AA)
                    acc_c += d_c

    # Uniformly dashed centerline
    d_thick = max(1, int(round(BOARD1_DASH_WIDTH_M * px_per_m)))
    period = BOARD1_DASH_LENGTH_M + BOARD1_DASH_GAP_M
    acc = 0.0
    cl = track.centerline
    n = len(cl)
    for i in range(n):
        x0, y0 = cl[i]
        x1, y1 = cl[(i + 1) % n]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg <= 1e-9:
            continue
        if (acc % period) < BOARD1_DASH_LENGTH_M:
            cv2.line(canvas, world_to_px(x0, y0), world_to_px(x1, y1), theme["dash_bgr"], d_thick, cv2.LINE_AA)
        acc += seg

    # Start / finish gate
    sx, sy, sh = track.sample(0.0)
    nx, ny = -math.sin(sh), math.cos(sh)
    hw = track.width * 0.62
    cv2.line(
        canvas,
        world_to_px(sx - nx * hw, sy - ny * hw),
        world_to_px(sx + nx * hw, sy + ny * hw),
        (60, 210, 75),
        max(2, b_thick),
        cv2.LINE_AA,
    )

    # Driven trajectory trail
    if len(trail_xy) >= 2:
        t_pts = np.array([world_to_px(*p) for p in trail_xy], dtype=np.int32)
        cv2.polylines(canvas, [t_pts], False, (0, 140, 255), max(2, int(round(0.006 * px_per_m))), cv2.LINE_AA)

    # Detailed RC car sprite
    draw_rc_car_topdown(canvas, vehicle, world_to_px, px_per_m, show_heading_ray=True)
    return canvas


def draw_pill(
    img: np.ndarray,
    x: int,
    y: int,
    lines: List[Tuple[str, Tuple[int, int, int]]],
    bg_alpha: float = 0.72,
    font_scale: float = 0.48,
) -> Tuple[int, int]:
    """Draw a clean semi-transparent HUD card and return (width, height)."""
    pad_x, pad_y = 10, 7
    line_h = int(round(36 * font_scale))
    max_tw = 0
    for txt, _ in lines:
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        max_tw = max(max_tw, tw)
    box_w = max_tw + 2 * pad_x
    box_h = len(lines) * line_h + 2 * pad_y

    ih, iw = img.shape[:2]
    x1 = min(iw - 1, x + box_w)
    y1 = min(ih - 1, y + box_h)
    if x1 <= x or y1 <= y:
        return 0, 0
    roi = img[y:y1, x:x1]
    dark = np.full_like(roi, (18, 20, 24))
    cv2.addWeighted(dark, bg_alpha, roi, 1.0 - bg_alpha, 0, roi)
    cv2.rectangle(img, (x, y), (x1, y1), (75, 80, 90), 1)

    for idx, (txt, col) in enumerate(lines):
        ty = y + pad_y + (idx + 1) * line_h - 4
        if ty < y1:
            cv2.putText(img, txt, (x + pad_x, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, col, 1, cv2.LINE_AA)
    return box_w, box_h
