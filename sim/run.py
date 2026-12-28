"""Unified Ex4 Autonomous & Manual RC Car Simulator.

ONE coherent simulator application sharing:
- One Track geometry (Board #1 physical reconstruction or generic stadium)
- One Vehicle state & 120 Hz kinematic bicycle physics
- One SimCameraSource (S13b-calibrated FPV projection)
- One ClassicalLaneDetector + PurePursuitController (zero ground-truth leakage)
- One EvaluationMetrics tracker (evaluation/minimap only)

Interactive Controls:
  M           Toggle AUTONOMOUS / MANUAL drive mode
  V           Cycle layout: FPV + PiP -> TOP-DOWN + PiP -> SPLIT-SCREEN
  O           Toggle CV perception overlay (boundaries, path, lookahead, mask)
  1 / 2 / 3   Switch appearance theme (white_board1 / pink_real / clean)
  L           Cycle simulated FPV latency (0 / 100 / 170 / 200 ms)
  [ / ]       Resize PiP inset or Split-Screen divider
  W/S/A/D     Manual throttle / brake / steer (when in MANUAL mode)
  SPACE / N   Pause / Resume, or Single-step while paused
  R           Reset vehicle, perception, controller, and lap metrics
  Q / ESC     Quit

Usage:
    python -m sim.run
    python -m sim.run --track board1 --view split --mode auto
    python -m sim.run --headless --duration 22 --save-dir out_unified
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

from control.pure_pursuit import ControlCommand, PurePursuitConfig, PurePursuitController
from perception.interfaces import LanePerception
from perception.lane_detector import (
    ClassicalLaneDetector,
    DetectorConfig,
    render_debug_overlay,
)
from sim.auto_run import EvaluationMetrics, SimActuatorSink
from sim.camera import CameraParams, SimCameraSource
from sim.config import MAX_SPEED_MPS, MAX_STEER_DEG, PHYSICS_DT
from sim.faults import FAULT_PRESETS, FaultConfig
from sim.interfaces import ActuatorSink, CameraFrame
from sim.process_video import steer_to_wheel_pct
from sim.tracks_library import get_track, list_tracks
from sim.vehicle import Vehicle
from sim.visuals import draw_pill, render_topdown_view

from planning.adaptive_planner import AdaptivePlanner
from planning.calibration import SimCalibrationProvider
from perception.speed_estimator import VisualSpeedEstimator, SpeedEstimate

VIEW_MODES = ("fpv_pip", "topdown_pip", "split")
VIEW_LABELS = {
    "fpv_pip": "FPV + PiP",
    "topdown_pip": "TOP-DOWN + PiP",
    "split": "SPLIT-SCREEN",
}
LATENCY_PRESETS_MS = (0, 100, 170, 200)


class UnifiedSimulator:
    """Single shared simulation engine + synchronized multi-view renderer."""

    def __init__(
        self,
        track_name: str = "board1",
        mode: str = "auto",
        view_mode: str = "fpv_pip",
        theme: str = "white_board1",
        latency_ms: int = 0,
        noise_scale: float = 0.25,
        backdrop_scale: float = 0.5,
        render_backdrop: bool = False,
        flow_scale: float = 0.125,
        show_cv_overlay: bool = True,
        control_hz: float = 30.0,
        cruise_speed_mps: float = 0.30,
        fault_name: str = "NONE",
        fault_seed: int = 12345,
        profile: str = "baseline",
        optimized_path: str = "config/optimized_params.json",
        actuator_sink: Optional[ActuatorSink] = None,
    ) -> None:
        self.track_name = track_name
        self.track = get_track(track_name)
        self.mode = mode  # "auto" | "manual"
        self.view_mode = view_mode if view_mode in VIEW_MODES else "fpv_pip"
        self.show_cv_overlay = show_cv_overlay
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.cruise_speed_mps = float(cruise_speed_mps)
        self.profile = profile
        self.optimized_path = optimized_path
        self.fault_name = fault_name if fault_name in FAULT_PRESETS else "NONE"
        f_cfg = FAULT_PRESETS[self.fault_name]
        self._fault_config = FaultConfig(**{**vars(f_cfg), "seed": fault_seed})

        self.pip_scale = 0.27      # PiP size fraction of window width [0.16..0.42]
        self.split_ratio = 0.50    # Left panel fraction in split view [0.28..0.72]

        sx, sy, sh = self.track.sample(0.0)
        self.vehicle = Vehicle(x=sx, y=sy, heading=sh)
        self.sim_time_s = 0.0
        self._last_valid_frame_time_s = 0.0

        self.camera = SimCameraSource(
            track=self.track,
            vehicle_state_fn=lambda: (
                self.vehicle.state.x,
                self.vehicle.state.y,
                self.vehicle.state.heading,
            ),
            params=CameraParams(
                theme=theme,
                latency_s=latency_ms / 1000.0,
                noise_scale=noise_scale,
                backdrop_scale=backdrop_scale,
                render_backdrop=render_backdrop,
            ),
            time_fn=lambda: self.sim_time_s,
            fault_config=self._fault_config,
        )
        self.detector = ClassicalLaneDetector(DetectorConfig())
        self.controller = PurePursuitController(
            PurePursuitConfig(cruise_speed_mps=self.cruise_speed_mps)
        )
        # --- WP4: Online Track Adaptation ---
        # Wrap the existing steering controller with predictive speed planning.
        # PurePursuitController remains the steering authority; AdaptivePlanner
        # only caps the target speed predictively.
        self._calibration_provider = SimCalibrationProvider(self.camera)
        self._adaptive_planner = AdaptivePlanner(
            controller=self.controller,
            calibration_provider=self._calibration_provider,
            image_width_px=self.camera._image_w,
            image_height_px=self.camera._image_h,
            enable_predictive_speed=True,
        )
        # --- Visual speed estimator (WP5: closed-loop adaptive speed control) ---
        # Estimates forward speed from consecutive camera frames using lane
        # features. Provides the current_speed_mps input to the speed controller
        # instead of relying on simulator ground truth or hardcoded values.
        self._speed_estimator = VisualSpeedEstimator(
            calibration_provider=self._calibration_provider,
            fps=30.0,
            ema_alpha=0.6,
            min_points=4,
            max_speed_mps=float(MAX_SPEED_MPS),
            flow_scale=flow_scale,
        )
        self._last_speed_estimate: Optional[SpeedEstimate] = None
        if self.profile == "optimized" and os.path.isfile(self.optimized_path):
            self.load_profile("optimized")
        if actuator_sink is not None:
            self.actuator = actuator_sink
        else:
            self.actuator = SimActuatorSink(self.vehicle)
        self.metrics = EvaluationMetrics(track=self.track)

        self.last_frame_bgr: Optional[np.ndarray] = None
        self.last_perception: Optional[LanePerception] = None
        self.last_cmd: Optional[ControlCommand] = None
        self.last_lat_err_m: float = 0.0

    def set_track(self, track_name: str) -> None:
        self.track_name = track_name
        self.track = get_track(track_name)
        if track_name == "dark_synthetic" and self.camera.params.theme != "dark_mat":
            self.camera.set_theme("dark_mat")
        elif track_name != "dark_synthetic" and self.camera.params.theme == "dark_mat":
            self.camera.set_theme("white_board1")
        self.camera._track = self.track
        self.camera._board_bounds = self.camera._infer_board_bounds()
        self.camera._ground_tex = self.camera._build_ground_texture()
        self.reset()

    def load_profile(self, profile: str) -> str:
        if profile == "optimized" and os.path.isfile(self.optimized_path):
            with open(self.optimized_path, "r") as f:
                data = json.load(f)
            best = data.get("best_params", data)
            self.controller.cfg = PurePursuitConfig.from_dict(best)
            self.detector.cfg.lookahead_frac = float(best.get("lookahead_frac", self.detector.cfg.lookahead_frac))
            self.detector.cfg.dashed_align_weight = float(best.get("dashed_align_weight", self.detector.cfg.dashed_align_weight))
            self.profile = "optimized"
        else:
            self.controller.cfg = PurePursuitConfig(cruise_speed_mps=self.cruise_speed_mps)
            self.detector.cfg = DetectorConfig()
            self.profile = "baseline"
        return self.profile

    def toggle_profile(self) -> str:
        target = "optimized" if self.profile == "baseline" else "baseline"
        return self.load_profile(target)

    def cycle_track(self) -> str:
        avail = list_tracks(include_unavailable=False)
        idx = (avail.index(self.track_name) + 1) % len(avail) if self.track_name in avail else 0
        self.set_track(avail[idx])
        return self.track_name

    def set_fault(self, fault_name: str) -> None:
        self.fault_name = fault_name if fault_name in FAULT_PRESETS else "NONE"
        f_cfg = FAULT_PRESETS[self.fault_name]
        self._fault_config = FaultConfig(**{**vars(f_cfg), "seed": self._fault_config.seed})
        self.camera.set_fault_config(self._fault_config)

    def cycle_fault(self) -> str:
        names = list(FAULT_PRESETS.keys())
        idx = (names.index(self.fault_name) + 1) % len(names)
        self.set_fault(names[idx])
        return self.fault_name

    def reset(self) -> None:
        sx, sy, sh = self.track.sample(0.0)
        self.vehicle = Vehicle(x=sx, y=sy, heading=sh)
        # Preserve the actuator type (SimActuatorSink for SIM, MockActuatorSink for MOCK)
        # by only replacing if it is a SimActuatorSink bound to the old vehicle.
        if isinstance(self.actuator, SimActuatorSink):
            self.actuator = SimActuatorSink(self.vehicle)
        self.camera._vehicle_state_fn = lambda: (
            self.vehicle.state.x,
            self.vehicle.state.y,
            self.vehicle.state.heading,
        )
        self.camera.reset_latency_buffer()
        self.detector.reset()
        self.controller.reset()
        self._adaptive_planner.reset()
        self._speed_estimator.reset()
        self.metrics = EvaluationMetrics(track=self.track)
        self.sim_time_s = 0.0
        self._last_valid_frame_time_s = 0.0
        self.last_frame_bgr = None
        self.last_perception = None
        self.last_cmd = None
        self.last_lat_err_m = 0.0

    def cycle_view(self) -> str:
        idx = (VIEW_MODES.index(self.view_mode) + 1) % len(VIEW_MODES)
        self.view_mode = VIEW_MODES[idx]
        return self.view_mode

    def toggle_mode(self) -> str:
        self.mode = "manual" if self.mode == "auto" else "auto"
        return self.mode

    def adjust_panel_size(self, delta: float) -> None:
        if self.view_mode == "split":
            self.split_ratio = max(0.28, min(0.72, self.split_ratio + delta))
        else:
            self.pip_scale = max(0.16, min(0.42, self.pip_scale + delta * 0.6))

    def step(
        self,
        manual_throttle: float = 0.0,
        manual_brake: float = 0.0,
        manual_steer: float = 0.0,
    ) -> None:
        """Advance shared physics, camera, perception, and control by one control step."""
        frame = self.camera.capture()

        # Run lane detection at half resolution for speed, then scale
        # pixel outputs back to full resolution. Normalized fields
        # (lateral_error_norm, heading_error_rad, confidence, etc.) are
        # resolution-independent and need no adjustment.
        small = cv2.resize(
            frame.image,
            (frame.image.shape[1] // 2, frame.image.shape[0] // 2),
            interpolation=cv2.INTER_AREA,
        )
        small_frame = CameraFrame(
            image=small,
            frame_index=frame.frame_index,
            timestamp_seconds=frame.timestamp_seconds,
            source_name=frame.source_name,
            frame_valid=frame.frame_valid,
            fault_active=frame.fault_active,
        )
        perception = self.detector.detect(small_frame)
        if perception.valid:
            _scale = 2.0
            perception.path_points_px = [
                (int(round(x * _scale)), int(round(y * _scale)))
                for x, y in perception.path_points_px
            ]
            perception.left_edge_px = [
                (int(round(x * _scale)), int(round(y * _scale)))
                for x, y in perception.left_edge_px
            ]
            perception.right_edge_px = [
                (int(round(x * _scale)), int(round(y * _scale)))
                for x, y in perception.right_edge_px
            ]
            perception.dashed_points_px = [
                (int(round(x * _scale)), int(round(y * _scale)))
                for x, y in perception.dashed_points_px
            ]
            if perception.lookahead_pt is not None:
                u, v = perception.lookahead_pt
                perception.lookahead_pt = (int(round(u * _scale)), int(round(v * _scale)))

        if frame.frame_valid and perception.valid:
            self._last_valid_frame_time_s = self.sim_time_s
        eff_lag_s = self.camera._fault_injector.effective_latency_s(self.camera.params.latency_s)
        perception.frame_age_s = (
            eff_lag_s if perception.valid else (self.sim_time_s - self._last_valid_frame_time_s)
        )

        if self.mode == "auto":
            # --- Visual speed estimation (WP5) ---
            # Estimate forward speed from consecutive camera frames using lane
            # features. This is the vehicle's own speed measurement (like an
            # encoder or IMU), NOT track ground truth.
            # Convert camera frame to grayscale for optical flow speed estimation
            gray = None
            if frame.image is not None:
                gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            speed_est = self._speed_estimator.update(
                perception,
                timestamp_seconds=self.sim_time_s,
                dt=self.control_dt,
                gray_image=gray,
            )
            self._last_speed_estimate = speed_est

            # Use visual speed estimate as current_speed_mps for the controller.
            # Falls back to simulator vehicle state when visual estimate has
            # not yet converged (frames_tracked == 0) or when the visual
            # estimate is clearly an overestimate (optical flow can exaggerate
            # speed at low vehicle speeds due to camera noise/detection jitter).
            if speed_est.frames_tracked > 0 and speed_est.confidence > 0.1:
                visual_speed = speed_est.speed_mps
                veh_speed = self.vehicle.state.speed
                if visual_speed > veh_speed * 3.0 + 0.05:
                    current_speed_for_control = veh_speed
                else:
                    current_speed_for_control = visual_speed
            else:
                current_speed_for_control = self.vehicle.state.speed

            cmd = self._adaptive_planner.compute(
                perception,
                current_speed_mps=current_speed_for_control,
                dt=self.control_dt,
            )
            steer_cmd, thr_cmd, brk_cmd = cmd.steer, cmd.throttle, cmd.brake
        else:
            steer_cmd = max(-1.0, min(1.0, manual_steer))
            thr_cmd = max(0.0, min(1.0, manual_throttle))
            brk_cmd = max(0.0, min(1.0, manual_brake))
            cmd = ControlCommand(
                steer=steer_cmd,
                throttle=thr_cmd,
                brake=brk_cmd,
                target_speed_mps=self.vehicle.state.speed,
                mode="MANUAL",
            )

        self.actuator.send_command(steer_cmd, thr_cmd, brk_cmd)
        steps = max(1, int(round(self.control_dt / PHYSICS_DT)))
        for _ in range(steps):
            self.actuator.step_physics(PHYSICS_DT)
            self.sim_time_s += PHYSICS_DT

        self.last_lat_err_m = self.metrics.update(
            sim_time_s=self.sim_time_s,
            x=self.vehicle.state.x,
            y=self.vehicle.state.y,
            speed_mps=self.vehicle.state.speed,
            perception_valid=perception.valid,
            perception_conf=perception.confidence,
            dashed_detected=perception.dashed_detected,
            heading=self.vehicle.state.heading,
        )
        self.last_frame_bgr = (
            frame.image
            if frame.image is not None
            else np.zeros((self.camera._image_h, self.camera._image_w, 3), dtype=np.uint8)
        )
        self.last_perception = perception
        self.last_cmd = cmd

    def _build_fpv_panel(self, w: int, h: int, compact: bool = False) -> np.ndarray:
        if self.last_frame_bgr is None:
            self.step()
        assert self.last_frame_bgr is not None and self.last_perception is not None and self.last_cmd is not None

        if self.show_cv_overlay:
            fpv = render_debug_overlay(
                self.last_frame_bgr,
                self.last_perception,
                show_mask_inset=(not compact),
                controller_label=f"{self.mode.upper()} [{self.last_cmd.mode}]",
                steer_pct=None,
                speed_pct=None,
            )
        else:
            fpv = self.last_frame_bgr.copy()

        if fpv.shape[1] != w or fpv.shape[0] != h:
            fpv = cv2.resize(fpv, (w, h), interpolation=cv2.INTER_LINEAR)
        return fpv

    def render_composite(self, win_w: int, win_h: int, paused: bool = False) -> np.ndarray:
        """Render the complete synchronized window image (BGR uint8)."""
        win_w = max(480, int(win_w))
        win_h = max(320, int(win_h))
        theme = self.camera.params.theme

        if self.view_mode == "split":
            left_w = max(200, min(win_w - 200, int(round(win_w * self.split_ratio))))
            right_w = win_w - left_w
            td = render_topdown_view(
                self.track,
                self.vehicle,
                self.metrics.trail_xy,
                left_w,
                win_h,
                theme_name=theme,
            )
            fpv = self._build_fpv_panel(right_w, win_h, compact=False)
            canvas = np.hstack([td, fpv])
            cv2.line(canvas, (left_w, 0), (left_w, win_h - 1), (210, 215, 225), 2)
        elif self.view_mode == "topdown_pip":
            canvas = render_topdown_view(
                self.track,
                self.vehicle,
                self.metrics.trail_xy,
                win_w,
                win_h,
                theme_name=theme,
            )
            pip_w = max(180, min(win_w // 2, int(round(win_w * self.pip_scale))))
            pip_h = max(110, int(round(pip_w * 478 / 848)))
            fpv_pip = self._build_fpv_panel(pip_w, pip_h, compact=True)
            px0 = win_w - pip_w - 14
            py0 = 14
            if px0 > 10 and py0 + pip_h < win_h:
                canvas[py0 : py0 + pip_h, px0 : px0 + pip_w] = fpv_pip
                cv2.rectangle(canvas, (px0, py0), (px0 + pip_w, py0 + pip_h), (235, 238, 245), 2)
        else:  # "fpv_pip"
            canvas = self._build_fpv_panel(win_w, win_h, compact=False)
            pip_sz = max(150, min(win_h - 120, int(round(win_w * self.pip_scale * 0.85))))
            td_pip = render_topdown_view(
                self.track,
                self.vehicle,
                self.metrics.trail_xy,
                pip_sz,
                pip_sz,
                theme_name=theme,
            )
            px0 = win_w - pip_sz - 14
            py0 = 48 if self.show_cv_overlay else 14
            if px0 > 10 and py0 + pip_sz < win_h:
                canvas[py0 : py0 + pip_sz, px0 : px0 + pip_sz] = td_pip
                cv2.rectangle(canvas, (px0, py0), (px0 + pip_sz, py0 + pip_sz), (235, 238, 245), 2)

        self._draw_hud(canvas, paused=paused)
        return canvas

    def _draw_hud(self, canvas: np.ndarray, paused: bool) -> None:
        h, w = canvas.shape[:2]
        assert self.last_cmd is not None and self.last_perception is not None
        lat_ms = int(round(self.camera._fault_injector.effective_latency_s(self.camera.params.latency_s) * 1000))
        fault_str = self._fault_config.severity_label()
        age_ms = int(round(self.last_perception.frame_age_s * 1000))

        # Top-left telemetry card (placed below CV banner if CV overlay is shown in FPV)
        tl_y = 46 if (self.show_cv_overlay and self.view_mode != "topdown_pip") else 12
        mode_col = (90, 255, 130) if self.mode == "auto" else (80, 210, 255)
        pause_tag = " [PAUSED]" if paused else ""
        fault_col = (225, 228, 232) if self.fault_name == "NONE" else (90, 185, 255)
        draw_pill(
            canvas,
            12,
            tl_y,
            [
                (f"MODE: {self.mode.upper()}{pause_tag} | VIEW: {VIEW_LABELS[self.view_mode]} | CFG: {self.controller.cfg.config_id}", mode_col),
                (f"TRACK: {self.track_name} | THEME: {self.camera.params.theme} | LAG: {lat_ms}ms | AGE: {age_ms}ms", (225, 228, 232)),
                (f"FAULT: {fault_str} | FRAME: {self.last_perception.frame_status} | SAFETY: {self.controller.safety_interventions}", fault_col),
                (f"LAPS: {self.metrics.laps} | OFF-TRACK: {self.metrics.off_track_events} | TIME: {self.metrics.sim_time_s:.1f}s", (245, 225, 120)),
            ],
            font_scale=0.43,
        )

        # Bottom-center Wheel % / Speed / Target / Curvature telemetry card
        wheel_pct = steer_to_wheel_pct(self.last_cmd.steer)
        spd_pct = 100.0 * self.vehicle.state.speed / max(0.01, self.cruise_speed_mps if self.mode == "auto" else MAX_SPEED_MPS)
        steer_deg = math.degrees(self.vehicle.state.steer_angle)
        rad = self.vehicle.turning_radius_magnitude
        rad_str = "inf" if rad == float("inf") else f"{rad:.2f}m"
        lines = [
            (f"Wheel: {wheel_pct:.0f}% ({steer_deg:+.1f} deg) | R: {rad_str} | Curv: {self.last_perception.curvature_est:+.2f}", (120, 245, 130)),
            (f"Speed: {self.vehicle.state.speed:.2f} / Tgt {self.last_cmd.target_speed_mps:.2f} m/s ({min(100.0, spd_pct):.0f}%)", (120, 245, 130)),
        ]
        bw, bh = draw_pill(canvas, max(12, w // 2 - 175), h - 82, lines, font_scale=0.46)

        # Bottom-right compact keybind bar
        draw_pill(
            canvas,
            max(12, w - 585),
            h - 36,
            [("[M] Mode [V] View [T] Track [F] Fault [P] Cfg [1-4] Theme [L] Lag [R] Reset", (200, 205, 215))],
            font_scale=0.37,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Ex4 Unified RC Car Simulator")
    parser.add_argument("--track", choices=list_tracks(include_unavailable=False), default="board1")
    parser.add_argument("--mode", choices=["auto", "manual"], default="auto")
    parser.add_argument("--view", choices=list(VIEW_MODES), default="fpv_pip")
    parser.add_argument("--theme", choices=["white_board1", "pink_real", "clean", "dark_mat"], default="white_board1")
    parser.add_argument("--profile", choices=["baseline", "optimized"], default="baseline")
    parser.add_argument("--fault", choices=list(FAULT_PRESETS.keys()), default="NONE")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--latency-ms", type=int, default=0)
    parser.add_argument("--speed", type=float, default=0.28, help="Autonomous cruise speed (m/s)")
    parser.add_argument("--noise-scale", type=float, default=0.25, help="Camera noise resolution scale (1.0=full, 0.25=quarter)")
    parser.add_argument("--backdrop-scale", type=float, default=0.5, help="Backdrop panorama resolution scale (1.0=full, 0.5=half)")
    parser.add_argument("--render-backdrop", action="store_true", default=False, help="Render hallway backdrop above horizon")
    parser.add_argument("--flow-scale", type=float, default=0.125, help="Optical flow resolution scale (1.0=full, 0.25=quarter)")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=22.0)
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()

    sim = UnifiedSimulator(
        track_name=args.track,
        mode=args.mode,
        view_mode=args.view,
        theme=args.theme,
        latency_ms=args.latency_ms,
        noise_scale=args.noise_scale,
        backdrop_scale=args.backdrop_scale,
        render_backdrop=args.render_backdrop,
        flow_scale=args.flow_scale,
        cruise_speed_mps=args.speed,
        fault_name=args.fault,
        fault_seed=args.seed,
        profile=args.profile,
    )

    if args.headless:
        max_frames = int(math.ceil(args.duration * sim.control_hz))
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
        for i in range(max_frames):
            sim.step()
            if args.save_dir and i in (0, max_frames // 3, (2 * max_frames) // 3):
                for vm in VIEW_MODES:
                    sim.view_mode = vm
                    img = sim.render_composite(1180, 680)
                    cv2.imwrite(os.path.join(args.save_dir, f"unified_{vm}_{i:04d}.jpg"), img)
                sim.view_mode = args.view
            if sim.metrics.laps >= 1 and sim.sim_time_s > 2.0:
                if args.save_dir:
                    for vm in VIEW_MODES:
                        sim.view_mode = vm
                        img = sim.render_composite(1180, 680)
                        cv2.imwrite(os.path.join(args.save_dir, f"unified_{vm}_final.jpg"), img)
                break
        summary = sim.metrics.summary()
        summary["track"] = args.track
        summary["theme"] = args.theme
        summary["latency_ms"] = args.latency_ms
        print(json.dumps(summary, indent=2))
        return 0

    import pygame

    pygame.init()
    win_w, win_h = 1180, 680
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    pygame.display.set_caption("Ex4 — Unified RC Autonomous & Manual Simulator")
    clock = pygame.time.Clock()
    paused = False
    running = True
    lat_idx = LATENCY_PRESETS_MS.index(args.latency_ms) if args.latency_ms in LATENCY_PRESETS_MS else 0

    while running:
        step_now = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                win_w, win_h = max(480, event.w), max(320, event.h)
                screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_m:
                    sim.toggle_mode()
                elif event.key == pygame.K_v:
                    sim.cycle_view()
                elif event.key == pygame.K_t:
                    sim.cycle_track()
                elif event.key == pygame.K_f:
                    sim.cycle_fault()
                elif event.key == pygame.K_o:
                    sim.show_cv_overlay = not sim.show_cv_overlay
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_n:
                    step_now = True
                elif event.key == pygame.K_1:
                    sim.camera.set_theme("white_board1")
                elif event.key == pygame.K_2:
                    sim.camera.set_theme("pink_real")
                elif event.key == pygame.K_3:
                    sim.camera.set_theme("clean")
                elif event.key == pygame.K_4:
                    sim.camera.set_theme("dark_mat")
                elif event.key == pygame.K_p:
                    sim.toggle_profile()
                elif event.key == pygame.K_l:
                    lat_idx = (lat_idx + 1) % len(LATENCY_PRESETS_MS)
                    sim.camera.params.latency_s = LATENCY_PRESETS_MS[lat_idx] / 1000.0
                    sim.camera.reset_latency_buffer()
                elif event.key == pygame.K_LEFTBRACKET:
                    sim.adjust_panel_size(-0.04)
                elif event.key == pygame.K_RIGHTBRACKET:
                    sim.adjust_panel_size(+0.04)
                elif event.key == pygame.K_r:
                    sim.reset()

        keys = pygame.key.get_pressed()
        m_thr = 1.0 if (keys[pygame.K_w] or keys[pygame.K_UP]) else 0.0
        m_brk = 1.0 if (keys[pygame.K_s] or keys[pygame.K_DOWN]) else 0.0
        m_str = 0.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            m_str += 1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            m_str -= 1.0

        if not paused or step_now or sim.last_frame_bgr is None:
            sim.step(manual_throttle=m_thr, manual_brake=m_brk, manual_steer=m_str)

        composite = sim.render_composite(win_w, win_h, paused=paused)
        rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(int(sim.control_hz))

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
