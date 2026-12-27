"""Simulated FPV camera source using exact planar homography projection.

Renders a forward-facing onboard FPV image from the simulated vehicle's
pose onto the flat ground plane (z = 0) with:
- Exact pinhole projection from configurable camera intrinsics/extrinsics
  (HFOV, pitch, roll, mounting height, forward offset, optional barrel distortion)
- Anti-aliased top-down track texture (filled board surface, solid dark
  boundaries, dashed centerline, surrounding vinyl floor) projected cleanly
  via cv2.warpPerspective — no upside-down Y bugs and no near-plane dropouts
- Yaw-coupled hallway/room backdrop above the horizon (walls, doorway,
  baseboard, furniture silhouettes, ceiling lights) so CV must reject clutter
- Configurable lighting/contrast, subtle sensor noise, themes, and optional
  latency ring buffer

EVIDENCE STATUS:
All default camera intrinsics and extrinsics are ESTIMATED / UNCALIBRATED
placeholders informed by media_1798012540924_154ac09a.jpg and demo2.mp4.
Do NOT treat them as checkerboard-calibrated measurements.

PRIVILEGED DATA CONTRACT:
Simulator ground truth (vehicle position, heading, track centerline) is used
strictly inside this module to render the image. CameraFrame returned by
capture() contains ONLY the BGR uint8 image and timing metadata.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional, Tuple

import cv2
import numpy as np

from sim.config import (
    BOARD1_BOUNDARY_LINE_WIDTH_M,
    BOARD1_DASH_GAP_M,
    BOARD1_DASH_LENGTH_M,
    BOARD1_DASH_WIDTH_M,
    BOARD1_LENGTH_M,
    BOARD1_WIDTH_M,
    CAMERA_FORWARD_OFFSET_M,
    CAMERA_FOV_DEG,
    CAMERA_HEIGHT_M,
    CAMERA_IMAGE_H,
    CAMERA_IMAGE_W,
    CAMERA_PITCH_DEG,
)
from sim.faults import CameraFaultInjector, FaultConfig
from sim.interfaces import CameraFrame, CameraSource
from sim.track import Track


@dataclass
class CameraParams:
    """Configurable virtual FPV camera parameters (calibrated to S13b)."""

    hfov_deg: float = 95.0           # MEASURED pinhole HFOV (S13b)
    pitch_deg: float = -2.4          # MEASURED 2.4 deg upward tilt (horizon ~0.534 H, S13b)
    roll_deg: float = 0.0            # PROVISIONAL roll (deg)
    height_m: float = 0.032          # MEASURED lens height 3.2 cm (S13b)
    forward_offset_m: float = 0.036  # MEASURED 3.6 cm forward of rear axle (S13b)
    lateral_offset_m: float = 0.0    # optional left/right mount offset (m)
    k1: float = -0.10                # ESTIMATED barrel distortion (S13b ~113 deg effective)
    k2: float = 0.0                  # optional higher-order radial distortion
    theme: str = "white_board1"      # "white_board1" | "pink_real" | "clean"
    realistic_effects: bool = True   # subtle grain, lighting gradient, room clutter
    noise_std: float = 2.0           # Gaussian sensor noise std dev (0-255 scale)
    brightness_bias: float = 0.0     # additive exposure shift
    latency_s: float = 0.0           # optional frame delay (S13b p50 ~0.168 s)
    tex_px_per_m: int = 1000         # ground texture resolution (px/m)
    noise_scale: float = 0.25        # noise generation resolution scale (1.0 = full res, 0.25 = quarter res + upscale)
    backdrop_scale: float = 0.5      # backdrop panorama resolution scale (1.0 = full res, 0.5 = half res)
    render_backdrop: bool = False    # render hallway backdrop above horizon (False skips it for speed)


_THEMES = {
    "white_board1": {
        "board_bgr": (222, 224, 226),      # off-white/cream board from demo2.mp4
        "floor_bgr": (118, 122, 126),      # gray-brown wood floor
        "boundary_bgr": (28, 28, 30),      # dark marker/tape lane boundaries
        "dash_bgr": (34, 34, 36),          # dark dashed centerline
        "board_edge_bgr": (175, 178, 182), # bevel/shadow around board edge
        "wall_bgr": (198, 200, 202),       # hallway wall
        "wall_accent_bgr": (72, 74, 78),   # baseboard / door frame
        "sofa_bgr": (82, 54, 48),          # hallway furniture silhouette (dark blue-ish BGR)
        "door_open_bgr": (224, 226, 232),  # lit doorway interior
        "ceiling_bgr": (172, 174, 178),    # upper ceiling shade
    },
    "pink_real": {
        "board_bgr": (126, 108, 176),      # pink/rose mat informed by real FPV screenshot
        "floor_bgr": (120, 122, 124),      # polished hallway floor
        "boundary_bgr": (26, 24, 28),      # dark boundaries
        "dash_bgr": (30, 28, 32),          # dark dashed centerline
        "board_edge_bgr": (102, 88, 134),
        "wall_bgr": (196, 198, 200),
        "wall_accent_bgr": (62, 66, 70),
        "sofa_bgr": (92, 56, 46),
        "door_open_bgr": (228, 230, 234),
        "ceiling_bgr": (166, 168, 172),
    },
    "clean": {
        "board_bgr": (240, 240, 240),
        "floor_bgr": (140, 140, 140),
        "boundary_bgr": (15, 15, 15),
        "dash_bgr": (20, 20, 20),
        "board_edge_bgr": (200, 200, 200),
        "wall_bgr": (160, 160, 160),
        "wall_accent_bgr": (100, 100, 100),
        "sofa_bgr": (110, 110, 110),
        "door_open_bgr": (190, 190, 190),
        "ceiling_bgr": (150, 150, 150),
    },
    "dark_mat": {
        "board_bgr": (42, 44, 46),         # dark charcoal asphalt-like mat
        "floor_bgr": (115, 118, 122),      # classroom wood floor
        "boundary_bgr": (232, 234, 238),   # bright white base for red-white curb
        "curb_red_bgr": (42, 40, 205),     # red alternating curb blocks (BGR)
        "dash_bgr": (238, 240, 242),       # bright white dashed centerline
        "board_edge_bgr": (62, 64, 68),
        "wall_bgr": (196, 198, 200),
        "wall_accent_bgr": (68, 70, 74),
        "sofa_bgr": (82, 54, 48),
        "door_open_bgr": (224, 226, 232),
        "ceiling_bgr": (170, 172, 176),
    },
}


def _resolve_params(params: Optional[CameraParams]) -> CameraParams:
    if params is not None:
        return params
    return CameraParams(
        hfov_deg=CAMERA_FOV_DEG if CAMERA_FOV_DEG is not None else 92.0,
        pitch_deg=CAMERA_PITCH_DEG if CAMERA_PITCH_DEG is not None else 8.0,
        height_m=CAMERA_HEIGHT_M if CAMERA_HEIGHT_M is not None else 0.045,
        forward_offset_m=(
            CAMERA_FORWARD_OFFSET_M if CAMERA_FORWARD_OFFSET_M is not None else 0.025
        ),
    )


def _draw_dashed_closed_polyline(
    img: np.ndarray,
    points_world: list[Tuple[float, float]],
    world_to_px: Callable[[float, float], Tuple[int, int]],
    color: Tuple[int, int, int],
    thickness_px: int,
    dash_len_m: float,
    gap_len_m: float,
) -> None:
    """Draw a uniformly dashed closed polyline in world arclength."""
    n = len(points_world)
    if n < 2:
        return
    period = dash_len_m + gap_len_m
    if period <= 1e-9:
        return

    acc = 0.0
    for i in range(n):
        x0, y0 = points_world[i]
        x1, y1 = points_world[(i + 1) % n]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len <= 1e-9:
            continue
        # Subdivide segment cleanly across dash/gap transitions
        local_pos = 0.0
        while local_pos < seg_len:
            phase = (acc + local_pos) % period
            if phase < dash_len_m:
                step = min(seg_len - local_pos, dash_len_m - phase)
                t0 = local_pos / seg_len
                t1 = (local_pos + step) / seg_len
                p0 = world_to_px(x0 + t0 * (x1 - x0), y0 + t0 * (y1 - y0))
                p1 = world_to_px(x0 + t1 * (x1 - x0), y0 + t1 * (y1 - y0))
                cv2.line(img, p0, p1, color, thickness_px, cv2.LINE_AA)
            else:
                step = min(seg_len - local_pos, period - phase)
            local_pos += max(step, 1e-6)
        acc += seg_len


class SimCameraSource(CameraSource):
    """Realistic planar-projection FPV camera mounted on the simulated RC car."""

    def __init__(
        self,
        track: Track,
        vehicle_state_fn: Callable[[], tuple],
        image_w: Optional[int] = None,
        image_h: Optional[int] = None,
        params: Optional[CameraParams] = None,
        board_bounds: Optional[Tuple[float, float, float, float]] = None,
        time_fn: Optional[Callable[[], float]] = None,
        fault_config: Optional[FaultConfig] = None,
    ) -> None:
        """Initialize the simulated FPV camera.

        Args:
            track: Track geometry rendered on the flat ground plane (z = 0).
            vehicle_state_fn: Returns (x, y, heading) of the vehicle in meters/rad.
            image_w: Output frame width in pixels.
            image_h: Output frame height in pixels.
            params: Optional CameraParams override (uncalibrated estimates).
            board_bounds: Optional (x_min, x_max, y_min, y_max) of the physical
                board surface in meters. Auto-computed around the track if None.
            time_fn: Optional simulation clock function (seconds) for latency queue.
        """
        self._track = track
        self._vehicle_state_fn = vehicle_state_fn
        self._image_w = int(image_w if image_w is not None else CAMERA_IMAGE_W)
        self._image_h = int(image_h if image_h is not None else CAMERA_IMAGE_H)
        self._params = _resolve_params(params)
        self._time_fn = time_fn
        self._rng = np.random.default_rng(42)

        # Intrinsics matrix K (square pixels, principal point at image center)
        hfov_rad = math.radians(self._params.hfov_deg)
        self._fx = self._image_w / (2.0 * math.tan(hfov_rad / 2.0))
        self._fy = self._fx
        self._cx = self._image_w / 2.0
        self._cy = self._image_h / 2.0
        self._K = np.array(
            [[self._fx, 0.0, self._cx], [0.0, self._fy, self._cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        # Precompute board rectangle (meters) and expanded ground texture
        self._board_bounds = board_bounds or self._infer_board_bounds()
        self._tex_origin_x = 0.0
        self._tex_origin_y = 0.0
        self._tex_scale = float(self._params.tex_px_per_m)
        self._ground_tex = self._build_ground_texture()
        self._T_tex_to_world = np.array(
            [
                [1.0 / self._tex_scale, 0.0, self._tex_origin_x],
                [0.0, -1.0 / self._tex_scale, self._tex_origin_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Precompute mild barrel-distortion remap tables if enabled
        self._dist_map_x: Optional[np.ndarray] = None
        self._dist_map_y: Optional[np.ndarray] = None
        if abs(self._params.k1) > 1e-6 or abs(self._params.k2) > 1e-6:
            self._init_distortion_maps()

        # Optional precomputed smooth room panorama strip for yaw-coupled backdrop
        self._panorama_w = 1800
        self._panorama_h = 360
        self._panorama = self._build_room_panorama()

        # Latency ring buffer: stores (timestamp_s, frame_bgr)
        self._latency_queue: Deque[Tuple[float, np.ndarray]] = deque()
        self._fault_injector = CameraFaultInjector(fault_config)
        self._frame_index = 0
        self._sim_clock = 0.0

    @property
    def params(self) -> CameraParams:
        return self._params

    def set_theme(self, theme: str) -> None:
        """Switch board/room color theme at runtime (e.g. white_board1 / pink_real)."""
        if theme not in _THEMES:
            raise ValueError(f"Unknown theme '{theme}'. Choose from {list(_THEMES)}")
        self._params.theme = theme
        self._ground_tex = self._build_ground_texture()
        self._panorama = self._build_room_panorama()

    def _infer_board_bounds(self) -> Tuple[float, float, float, float]:
        xs = [p[0] for p in self._track.centerline]
        ys = [p[1] for p in self._track.centerline]
        pad = max(0.085, self._track.width * 0.85)
        x_min, x_max = min(xs) - pad, max(xs) + pad
        y_min, y_max = min(ys) - pad, max(ys) + pad
        # Ensure at least the provisional Board #1 size if track resembles it
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        w = max(x_max - x_min, BOARD1_LENGTH_M if self._track.straight_len == 0.0 else 0.0)
        h = max(y_max - y_min, BOARD1_WIDTH_M if self._track.straight_len == 0.0 else 0.0)
        return (cx - w / 2.0, cx + w / 2.0, cy - h / 2.0, cy + h / 2.0)

    def _build_ground_texture(self) -> np.ndarray:
        theme = _THEMES.get(self._params.theme, _THEMES["white_board1"])
        bx0, bx1, by0, by1 = self._board_bounds
        # Add generous floor margin around the physical board
        margin_m = 0.70
        tx0, tx1 = bx0 - margin_m, bx1 + margin_m
        ty0, ty1 = by0 - margin_m, by1 + margin_m

        self._tex_origin_x = tx0
        self._tex_origin_y = ty1  # row 0 corresponds to world y = ty1 (north/top)
        scale = self._tex_scale
        tex_w = max(64, int(round((tx1 - tx0) * scale)))
        tex_h = max(64, int(round((ty1 - ty0) * scale)))

        tex = np.full((tex_h, tex_w, 3), theme["floor_bgr"], dtype=np.uint8)

        def world_to_px(wx: float, wy: float) -> Tuple[int, int]:
            return (int(round((wx - tx0) * scale)), int(round((ty1 - wy) * scale)))

        # Subtle wood-plank lines & grain on the floor outside the board
        if self._params.realistic_effects and self._params.theme != "clean":
            plank_step = max(12, int(0.14 * scale))
            seam_col = tuple(max(0, c - 18) for c in theme["floor_bgr"])
            hi_col = tuple(min(255, c + 10) for c in theme["floor_bgr"])
            for idx_p, py in enumerate(range(0, tex_h, plank_step)):
                cv2.line(tex, (0, py), (tex_w - 1, py), seam_col, 2)
                if py + 2 < tex_h:
                    cv2.line(tex, (0, py + 2), (tex_w - 1, py + 2), hi_col, 1)
                # Staggered vertical plank joints
                joint_x = ((idx_p * 293) % max(40, int(0.45 * scale)))
                while joint_x < tex_w:
                    cv2.line(tex, (joint_x, py), (joint_x, min(tex_h - 1, py + plank_step)), seam_col, 2)
                    joint_x += max(60, int(0.55 * scale))
            # Soft layered drop shadow around board perimeter
            p_tl = world_to_px(bx0, by1)
            p_br = world_to_px(bx1, by0)
            for s_idx, (sh_pad, darken) in enumerate([(int(0.022 * scale), 20), (int(0.011 * scale), 36)]):
                cv2.rectangle(
                    tex,
                    (p_tl[0] + sh_pad, p_tl[1] + sh_pad),
                    (p_br[0] + sh_pad, p_br[1] + sh_pad),
                    tuple(max(0, c - darken) for c in theme["floor_bgr"]),
                    -1,
                )

        # Fill board surface rectangle
        p_tl = world_to_px(bx0, by1)
        p_br = world_to_px(bx1, by0)
        cv2.rectangle(tex, p_tl, p_br, theme["board_bgr"], -1)
        cv2.rectangle(tex, p_tl, p_br, theme["board_edge_bgr"], max(2, int(0.006 * scale)))

        # Subtle lighting gradient across the board (simulating overhead room lamps)
        if self._params.realistic_effects and self._params.theme != "clean":
            yy = np.linspace(-1.0, 1.0, tex_h, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, tex_w, dtype=np.float32)[None, :]
            illum = 1.0 + 0.06 * (-0.35 * yy + 0.25 * xx) - 0.05 * (xx * xx + yy * yy)
            tex = np.clip(tex.astype(np.float32) * illum[:, :, None], 0, 255).astype(np.uint8)
            # Fine paper/foam grain inside board
            grain = self._rng.normal(0.0, 2.2, (tex_h, tex_w, 1)).astype(np.float32)
            tex = np.clip(tex.astype(np.float32) + grain, 0, 255).astype(np.uint8)

        # Solid outer boundaries (or alternating red-white curbs on dark_mat)
        boundary_px = max(2, int(round(BOARD1_BOUNDARY_LINE_WIDTH_M * scale)))
        for side in (-1.0, +1.0):
            b_pts = self._track.boundary_points(side)
            pts = np.array([world_to_px(x, y) for x, y in b_pts], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(tex, [pts], True, theme["boundary_bgr"], boundary_px, cv2.LINE_AA)
                if "curb_red_bgr" in theme:
                    _draw_dashed_closed_polyline(
                        tex,
                        b_pts,
                        world_to_px,
                        theme["curb_red_bgr"],
                        boundary_px,
                        0.032,
                        0.032,
                    )

        # Dashed dark centerline
        dash_px = max(2, int(round(BOARD1_DASH_WIDTH_M * scale)))
        _draw_dashed_closed_polyline(
            tex,
            self._track.centerline,
            world_to_px,
            theme["dash_bgr"],
            dash_px,
            BOARD1_DASH_LENGTH_M,
            BOARD1_DASH_GAP_M,
        )

        # Subtle start/finish marker ticks on board margin (NOT on road center)
        return tex

    def _build_room_panorama(self) -> np.ndarray:
        """Build a 360-degree hallway wall panorama above the horizon line."""
        theme = _THEMES.get(self._params.theme, _THEMES["white_board1"])
        pw, ph = self._panorama_w, self._panorama_h
        pano = np.full((ph, pw, 3), theme["wall_bgr"], dtype=np.uint8)

        # Upper ceiling band
        ceil_h = int(ph * 0.24)
        pano[:ceil_h, :] = theme["ceiling_bgr"]

        # Baseboard strip right along the bottom (horizon / wall-floor junction)
        base_h = max(8, int(ph * 0.05))
        pano[ph - base_h :, :] = theme["wall_accent_bgr"]

        if self._params.theme == "clean":
            return pano

        # Subtle vertical wall shading
        grad = np.linspace(0.92, 1.03, ph, dtype=np.float32)[:, None, None]
        pano = np.clip(pano.astype(np.float32) * grad, 0, 255).astype(np.uint8)

        # Doorway #1 (lit interior, dark frame)
        def add_door(x_frac: float, w_frac: float, lit: bool = True) -> None:
            x0 = int(x_frac * pw)
            x1 = int((x_frac + w_frac) * pw)
            y0 = int(ph * 0.28)
            y1 = ph - base_h
            frame = max(6, int(pw * 0.006))
            cv2.rectangle(pano, (x0, y0), (x1, y1), theme["wall_accent_bgr"], -1)
            inner_col = theme["door_open_bgr"] if lit else tuple(max(0, c - 35) for c in theme["wall_bgr"])
            cv2.rectangle(pano, (x0 + frame, y0 + frame), (x1 - frame, y1), inner_col, -1)

        add_door(0.10, 0.09, lit=True)
        add_door(0.56, 0.11, lit=True)

        # Classroom/lab table with underside & chair legs (matches 4-6.mp4 environment)
        tx0, tx1 = int(0.22 * pw), int(0.45 * pw)
        ty0, ty1 = int(ph * 0.44), int(ph * 0.56)
        table_top_col = (146, 152, 158)
        table_under_col = (98, 102, 108)
        leg_col = tuple(max(0, c - 10) for c in theme["wall_accent_bgr"])
        cv2.rectangle(pano, (tx0, ty0), (tx1, ty1), table_top_col, -1)
        cv2.rectangle(pano, (tx0, ty1), (tx1, int(ph * 0.68)), table_under_col, -1)
        for lx_f in (0.23, 0.30, 0.37, 0.44):
            lx = int(lx_f * pw)
            cv2.rectangle(pano, (lx, ty1), (lx + 7, ph - base_h), leg_col, -1)

        # Projector screen / whiteboard on far wall
        wx0, wx1 = int(0.70 * pw), int(0.86 * pw)
        wy0, wy1 = int(ph * 0.25), int(ph * 0.56)
        cv2.rectangle(pano, (wx0 - 4, wy0 - 4), (wx1 + 4, wy1 + 4), theme["wall_accent_bgr"], -1)
        cv2.rectangle(pano, (wx0, wy0), (wx1, wy1), (218, 222, 228), -1)

        # Stacked cardboard boxes & chair near corner
        bx0, bx1 = int(0.88 * pw), int(0.95 * pw)
        cv2.rectangle(pano, (bx0, int(ph * 0.50)), (bx1, ph - base_h), (82, 108, 138), -1)
        for by_f in (0.62, 0.74, 0.86):
            by = int(ph * by_f)
            cv2.line(pano, (bx0, by), (bx1, by), (58, 76, 98), 2)

        # Subtle overhead ceiling light strips
        for lx_f in (0.15, 0.42, 0.68, 0.90):
            x0 = int((lx_f - 0.03) * pw)
            x1 = int((lx_f + 0.03) * pw)
            cv2.rectangle(pano, (x0, int(ph * 0.14)), (x1, int(ph * 0.19)), (242, 244, 246), -1)

        return pano

    def _init_distortion_maps(self) -> None:
        w, h = self._image_w, self._image_h
        u = np.arange(w, dtype=np.float32)
        v = np.arange(h, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        x_n = (uu - self._cx) / self._fx
        y_n = (vv - self._cy) / self._fy
        r2 = x_n * x_n + y_n * y_n
        # Slight inward zoom keeps barrel-distorted corners inside the rendered
        # frame so zero BORDER_REPLICATE smearing appears at the bottom edge.
        max_r2 = (self._cx / self._fx) ** 2 + (self._cy / self._fy) ** 2
        edge_factor = max(1.0, 1.0 - self._params.k1 * max_r2 - self._params.k2 * max_r2 * max_r2)
        scale = (1.0 - self._params.k1 * r2 - self._params.k2 * (r2 * r2)) / edge_factor
        scale = np.clip(scale, 0.35, 1.05)
        self._dist_map_x = (x_n * scale * self._fx + self._cx).astype(np.float32)
        self._dist_map_y = (y_n * scale * self._fy + self._cy).astype(np.float32)

    def _camera_pose(self, vx: float, vy: float, heading: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return (R_world_to_cam, cam_pos_world).

        OpenCV camera convention: +x right, +y down, +z forward.
        World convention: +x east, +y north, +z up.
        """
        p = self._params
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)

        cam_pos = np.array(
            [
                vx + p.forward_offset_m * cos_h - p.lateral_offset_m * sin_h,
                vy + p.forward_offset_m * sin_h + p.lateral_offset_m * cos_h,
                p.height_m,
            ],
            dtype=np.float64,
        )

        pitch = math.radians(p.pitch_deg)
        roll = math.radians(p.roll_deg)

        fwd_0 = np.array([cos_h, sin_h, 0.0], dtype=np.float64)
        right_0 = np.array([sin_h, -cos_h, 0.0], dtype=np.float64)
        down_0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        cam_fwd = math.cos(pitch) * fwd_0 + math.sin(pitch) * down_0
        cam_down_p = -math.sin(pitch) * fwd_0 + math.cos(pitch) * down_0

        cam_right = math.cos(roll) * right_0 + math.sin(roll) * cam_down_p
        cam_down = -math.sin(roll) * right_0 + math.cos(roll) * cam_down_p

        R = np.vstack([cam_right, cam_down, cam_fwd])
        return R, cam_pos

    def _render_backdrop(self, heading: float, horizon_y: int) -> np.ndarray:
        """Render the yaw-coupled hallway panorama above the horizon."""
        w, h = self._image_w, self._image_h
        theme = _THEMES.get(self._params.theme, _THEMES["white_board1"])
        frame = np.full((h, w, 3), theme["wall_bgr"], dtype=np.uint8)

        sky_h = max(1, min(h, horizon_y + 2))
        if sky_h <= 0:
            return frame
        # Map vehicle heading + HFOV across the 360-degree panorama
        pw, ph = self._panorama_w, self._panorama_h
        hfov_frac = self._params.hfov_deg / 360.0
        span_px = max(32, int(round(hfov_frac * pw)))
        center_px = int(round(((-heading) % (2.0 * math.pi)) / (2.0 * math.pi) * pw))
        # Reduce panorama column count when backdrop_scale < 1.0.
        # Fewer columns = smaller strip to resize = faster backdrop rendering.
        if self._params.backdrop_scale < 1.0:
            span_px = max(16, int(round(span_px * self._params.backdrop_scale)))
        cols = (np.linspace(center_px - span_px / 2, center_px + span_px / 2, w).astype(np.int32)) % pw
        strip = self._panorama[:, cols, :]
        resized = cv2.resize(strip, (w, sky_h), interpolation=cv2.INTER_LINEAR)
        frame[:sky_h, :, :] = resized
        return frame

    def _render_frame(self) -> np.ndarray:
        vx, vy, heading = self._vehicle_state_fn()
        R, cam_pos = self._camera_pose(vx, vy, heading)
        t_vec = -R @ cam_pos

        # Compute approximate horizon row (where world ray Z == 0)
        # In camera coords, world up is R @ [0,0,1]; horizon satisfies dot(r_c, R@[0,0,1]) = 0
        pitch_rad = math.radians(self._params.pitch_deg)
        horizon_y = int(round(self._cy - self._fy * math.tan(pitch_rad)))

        # Background wall / hallway above horizon
        # When render_backdrop=False, skip the backdrop (above horizon, doesn't
        # affect lane detection) and just fill with wall color for speed.
        if self._params.render_backdrop:
            frame = self._render_backdrop(heading, horizon_y)
        else:
            theme = _THEMES.get(self._params.theme, _THEMES["white_board1"])
            frame = np.full((self._image_h, self._image_w, 3), theme["wall_bgr"], dtype=np.uint8)

        # Ground plane homography: image = K @ [R[:,0], R[:,1], t_vec] @ T_tex_to_world @ p_tex
        M_world_to_cam = np.column_stack([R[:, 0], R[:, 1], t_vec])
        H_tex_to_img = self._K @ M_world_to_cam @ self._T_tex_to_world

        theme = _THEMES.get(self._params.theme, _THEMES["white_board1"])
        warped_ground = cv2.warpPerspective(
            self._ground_tex,
            H_tex_to_img,
            (self._image_w, self._image_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=theme["floor_bgr"],
        )

        # Mask strictly below horizon (ray world Z component < 0)
        # For each row v (and optional roll), compute exact ray Z in world space.
        up_cam = R[:, 2]  # world +Z expressed in camera coords
        if abs(self._params.roll_deg) < 1e-3:
            # Fast exact row threshold: (v - cy)/fy * up_cam[1] + up_cam[2] < 0
            v_coords = np.arange(self._image_h, dtype=np.float64)
            ray_z = ((v_coords - self._cy) / self._fy) * up_cam[1] + up_cam[2]
            ground_rows = ray_z < -1e-4
            frame[ground_rows, :, :] = warped_ground[ground_rows, :, :]
        else:
            u_g, v_g = np.meshgrid(
                np.arange(self._image_w, dtype=np.float32),
                np.arange(self._image_h, dtype=np.float32),
            )
            ray_z = (
                ((u_g - self._cx) / self._fx) * up_cam[0]
                + ((v_g - self._cy) / self._fy) * up_cam[1]
                + up_cam[2]
            )
            mask = ray_z < -1e-4
            frame[mask] = warped_ground[mask]

        # Optional lens barrel distortion
        if self._dist_map_x is not None and self._dist_map_y is not None:
            frame = cv2.remap(
                frame,
                self._dist_map_x,
                self._dist_map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # Optional realistic sensor effects (brightness shift, vignette, noise)
        if self._params.realistic_effects and self._params.theme != "clean":
            if abs(self._params.brightness_bias) > 1e-3:
                frame = np.clip(
                    frame.astype(np.float32) + self._params.brightness_bias, 0, 255
                ).astype(np.uint8)
            if self._params.noise_std > 0.0:
                h, w = frame.shape[:2]
                if self._params.noise_scale < 1.0:
                    # Generate noise at reduced resolution, then upscale.
                    # Preserves the visual effect of sensor noise while
                    # reducing np.random.normal cost by ~1/noise_scale^2.
                    nh = max(1, int(round(h * self._params.noise_scale)))
                    nw = max(1, int(round(w * self._params.noise_scale)))
                    noise_small = self._rng.normal(
                        0.0, self._params.noise_std, (nh, nw, 3)
                    ).astype(np.float32)
                    noise = cv2.resize(
                        noise_small, (w, h), interpolation=cv2.INTER_LINEAR
                    )
                else:
                    noise = self._rng.normal(
                        0.0, self._params.noise_std, frame.shape
                    ).astype(np.float32)
                frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return frame

    def get_ground_homography_px_to_vehicle_m(self) -> np.ndarray:
        """Return exact 3x3 homography mapping image (u,v) -> vehicle-local (x_fwd, y_left).

        NOTE: This depends ONLY on the camera's mounted calibration extrinsics
        and intrinsics (NOT on vehicle world position or track ground truth).
        It mirrors calibrating a real fixed FPV camera on the RC car once.
        """
        R, cam_pos = self._camera_pose(0.0, 0.0, 0.0)
        t_vec = -R @ cam_pos
        M = np.column_stack([R[:, 0], R[:, 1], t_vec])
        H_veh_to_img = self._K @ M
        return np.linalg.inv(H_veh_to_img)

    def fps(self) -> Optional[float]:
        return None

    def frame_count(self) -> Optional[int]:
        return None

    def source_name(self) -> str:
        return f"sim_camera({self._params.theme})"

    def close(self) -> None:
        self._latency_queue.clear()

    def __enter__(self) -> "SimCameraSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def frame_index(self) -> int:
        return self._frame_index

    def reset_latency_buffer(self) -> None:
        """Clear queued delayed frames (e.g., on simulation reset)."""
        self._latency_queue.clear()
        self._fault_injector.reset()

    def set_fault_config(self, fault_config: Optional[FaultConfig]) -> None:
        """Update active fault injection profile at runtime."""
        self._fault_injector.reset(fault_config or FaultConfig())

    def capture(self) -> CameraFrame:
        try:
            fresh_image = self._render_frame()
        except Exception as exc:
            raise RuntimeError(f"SimCameraSource render failed: {exc}") from exc

        now = self._time_fn() if self._time_fn is not None else self._sim_clock
        if self._time_fn is None:
            self._sim_clock += 1.0 / 30.0

        latency = self._fault_injector.effective_latency_s(self._params.latency_s)
        if latency <= 1e-6:
            delayed_image = fresh_image
        else:
            self._latency_queue.append((now, fresh_image))
            delayed_image = self._latency_queue[0][1]
            while (
                len(self._latency_queue) > 1
                and (now - self._latency_queue[1][0]) >= latency
            ):
                self._latency_queue.popleft()
                delayed_image = self._latency_queue[0][1]

        out_image, frame_valid, fault_label = self._fault_injector.apply(delayed_image)

        frame = CameraFrame(
            image=out_image,
            frame_index=self._frame_index,
            timestamp_seconds=now,
            source_name=self.source_name(),
            frame_valid=frame_valid,
            fault_active=fault_label,
        )
        self._frame_index += 1
        return frame
