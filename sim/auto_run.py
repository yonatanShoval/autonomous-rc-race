"""Closed-loop autonomous RC simulator (camera -> CV -> controller -> vehicle).

Strictly enforces the zero-ground-truth architecture:
    Vehicle state -> SimCameraSource -> CameraFrame (BGR image only)
                  -> ClassicalLaneDetector -> LanePerception
                  -> PurePursuitController -> ControlCommand
                  -> SimActuatorSink -> Vehicle dynamics

Ground-truth track geometry (Track.nearest_point) is accessed ONLY by the
independent EvaluationMetrics recorder and the optional top-right PiP minimap
for human diagnostics.

Usage:
    # Interactive PiP window (like reference autonomous simulator)
    python -m sim.auto_run

    # Headless reproducible benchmark & visual snapshot export
    python -m sim.auto_run --headless --duration 25 --save-dir scratch_eval

    # With simulated wireless FPV latency (e.g. 120 ms) and pink theme
    python -m sim.auto_run --theme pink_real --latency-ms 120
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from control.pure_pursuit import PurePursuitConfig, PurePursuitController
from perception.lane_detector import (
    ClassicalLaneDetector,
    DetectorConfig,
    render_debug_overlay,
)
from sim.board1_track import board1_metadata, make_board1_track
from sim.camera import CameraParams, SimCameraSource
from sim.config import MAX_SPEED_MPS, PHYSICS_DT
from sim.interfaces import ActuatorSink
from sim.track import Track, make_track
from sim.vehicle import Vehicle


class SimActuatorSink(ActuatorSink):
    """Adapter forwarding controller commands to the simulated Vehicle."""

    def __init__(self, vehicle: Vehicle) -> None:
        self._vehicle = vehicle
        self.last_steer: float = 0.0
        self.last_throttle: float = 0.0
        self.last_brake: float = 0.0

    def send_command(self, steer: float, throttle: float, brake: float = 0.0) -> None:
        self.last_steer = max(-1.0, min(1.0, float(steer)))
        self.last_throttle = max(0.0, min(1.0, float(throttle)))
        self.last_brake = max(0.0, min(1.0, float(brake)))

    def step_physics(self, dt: float) -> None:
        self._vehicle.apply_input(
            self.last_throttle,
            self.last_brake,
            self.last_steer,
            dt,
        )

    def close(self) -> None:
        pass


@dataclass
class EvaluationMetrics:
    """Ground-truth evaluation tracker (NEVER passed to CV or controller)."""

    track: Track
    sim_time_s: float = 0.0
    distance_m: float = 0.0
    progress_m: float = 0.0
    prev_s: Optional[float] = None
    laps: int = 0
    lap_times_s: List[float] = field(default_factory=list)
    lap_start_time_s: float = 0.0
    lap_summaries: List[dict] = field(default_factory=list)
    clean_laps: int = 0
    off_track_laps: int = 0
    _lap_off_track_events: int = 0
    _lap_min_clearance_m: float = float("inf")
    off_track_events: int = 0
    off_track_frames: int = 0
    currently_off_track: bool = False
    rear_axle_off_track_events: int = 0
    rear_axle_off_track_frames: int = 0
    currently_rear_axle_off_track: bool = False
    invalid_projection_frames: int = 0
    ambiguous_projection_frames: int = 0
    min_left_clearance_m: float = float("inf")
    min_right_clearance_m: float = float("inf")
    min_footprint_clearance_m: float = float("inf")
    total_frames: int = 0
    valid_perception_frames: int = 0
    dashed_frames: int = 0
    sum_abs_lat_err_m: float = 0.0
    max_abs_lat_err_m: float = 0.0
    sum_conf: float = 0.0
    sum_speed_mps: float = 0.0
    max_speed_mps: float = 0.0
    trail_xy: List[Tuple[float, float]] = field(default_factory=list)
    prev_xy: Optional[Tuple[float, float]] = None

    def update(
        self,
        sim_time_s: float,
        x: float,
        y: float,
        speed_mps: float,
        perception_valid: bool,
        perception_conf: float,
        dashed_detected: bool,
        heading: Optional[float] = None,
    ) -> float:
        """Record one frame and return signed lateral error (m, for display/log)."""
        self.sim_time_s = sim_time_s
        max_fwd = max(0.22, speed_mps * 0.15 + 0.10)
        if heading is not None:
            fp = self.track.evaluate_footprint(
                x, y, heading, prev_s=self.prev_s, max_fwd_m=max_fwd
            )
            s = fp["s"]
            lat_err = fp["lat_err_m"]
            proj_valid = fp["projection_valid"]
            branch_ambig = fp["branch_ambiguous"]
            footprint_on = fp["footprint_on_track"]
            rear_on = fp["rear_axle_on_track"]
            self.min_left_clearance_m = min(self.min_left_clearance_m, fp["left_clearance_m"])
            self.min_right_clearance_m = min(self.min_right_clearance_m, fp["right_clearance_m"])
            self.min_footprint_clearance_m = min(self.min_footprint_clearance_m, fp["min_clearance_m"])
            self._lap_min_clearance_m = min(self._lap_min_clearance_m, fp["min_clearance_m"])
        else:
            s, lat_err, _, _, _, proj_valid, branch_ambig = self.track.nearest_point_continuous(
                x, y, prev_s=self.prev_s, max_fwd_m=max_fwd
            )
            rear_on = proj_valid and (abs(lat_err) <= (self.track.width / 2.0))
            footprint_on = rear_on

        if not proj_valid:
            self.invalid_projection_frames += 1
        if branch_ambig:
            self.ambiguous_projection_frames += 1

        total_len = self.track.total_length()

        if self.prev_xy is not None:
            self.distance_m += math.hypot(x - self.prev_xy[0], y - self.prev_xy[1])
        self.prev_xy = (x, y)

        if self.prev_s is not None and proj_valid:
            ds = s - self.prev_s
            if ds < -0.5 * total_len:
                ds += total_len
            elif ds > 0.5 * total_len:
                ds -= total_len
            self.progress_m += ds
            expected_laps = int(self.progress_m // total_len) if self.progress_m >= 0 else 0
            if expected_laps > self.laps:
                self.laps = expected_laps
                lap_time = sim_time_s - self.lap_start_time_s
                lap_clear = self._lap_off_track_events == 0 and (
                    not math.isfinite(self._lap_min_clearance_m) or self._lap_min_clearance_m > 0.0
                )
                self.lap_times_s.append(lap_time)
                self.lap_summaries.append({
                    "lap": self.laps,
                    "lap_time_s": round(lap_time, 3),
                    "clean": bool(lap_clear),
                    "off_track_events": self._lap_off_track_events,
                    "min_clearance_cm": (
                        round(100.0 * self._lap_min_clearance_m, 2)
                        if math.isfinite(self._lap_min_clearance_m)
                        else None
                    ),
                })
                if lap_clear:
                    self.clean_laps += 1
                else:
                    self.off_track_laps += 1
                self._lap_off_track_events = 0
                self._lap_min_clearance_m = float("inf")
                self.lap_start_time_s = sim_time_s
        if proj_valid:
            self.prev_s = s

        if not footprint_on:
            self.off_track_frames += 1
            if not self.currently_off_track:
                self.off_track_events += 1
                self._lap_off_track_events += 1
                self.currently_off_track = True
        else:
            self.currently_off_track = False

        if not rear_on:
            self.rear_axle_off_track_frames += 1
            if not self.currently_rear_axle_off_track:
                self.rear_axle_off_track_events += 1
                self.currently_rear_axle_off_track = True
        else:
            self.currently_rear_axle_off_track = False

        self.total_frames += 1
        if perception_valid:
            self.valid_perception_frames += 1
        if dashed_detected:
            self.dashed_frames += 1
        abs_lat = abs(lat_err)
        self.sum_abs_lat_err_m += abs_lat
        self.max_abs_lat_err_m = max(self.max_abs_lat_err_m, abs_lat)
        self.sum_conf += perception_conf
        self.sum_speed_mps += speed_mps
        self.max_speed_mps = max(self.max_speed_mps, speed_mps)

        if not self.trail_xy or math.hypot(x - self.trail_xy[-1][0], y - self.trail_xy[-1][1]) > 0.015:
            self.trail_xy.append((x, y))
            if len(self.trail_xy) > 900:
                self.trail_xy.pop(0)

        return lat_err

    def summary(self) -> dict:
        n = max(1, self.total_frames)
        return {
            "sim_time_s": round(self.sim_time_s, 3),
            "laps_completed": self.laps,
            "lap_times_s": [round(t, 3) for t in self.lap_times_s],
            "clean_laps": self.clean_laps,
            "off_track_laps": self.off_track_laps,
            "all_laps_clean": bool(self.laps > 0 and self.clean_laps == self.laps),
            "lap_summaries": list(self.lap_summaries),
            "distance_m": round(self.distance_m, 3),
            "progress_m": round(self.progress_m, 3),
            "track_length_m": round(self.track.total_length(), 3),
            "off_track_events": self.off_track_events,
            "off_track_rate_pct": round(100.0 * self.off_track_frames / n, 2),
            "rear_axle_off_track_events": self.rear_axle_off_track_events,
            "rear_axle_off_track_rate_pct": round(100.0 * self.rear_axle_off_track_frames / n, 2),
            "min_left_clearance_cm": round(100.0 * self.min_left_clearance_m, 2) if self.min_left_clearance_m < 1e6 else None,
            "min_right_clearance_cm": round(100.0 * self.min_right_clearance_m, 2) if self.min_right_clearance_m < 1e6 else None,
            "min_footprint_clearance_cm": round(100.0 * self.min_footprint_clearance_m, 2) if self.min_footprint_clearance_m < 1e6 else None,
            "invalid_projection_frames": self.invalid_projection_frames,
            "ambiguous_projection_frames": self.ambiguous_projection_frames,
            "mean_abs_lat_err_cm": round(100.0 * self.sum_abs_lat_err_m / n, 2),
            "max_abs_lat_err_cm": round(100.0 * self.max_abs_lat_err_m, 2),
            "lane_half_width_cm": round(100.0 * self.track.width / 2.0, 2),
            "valid_perception_pct": round(100.0 * self.valid_perception_frames / n, 2),
            "dashed_detect_pct": round(100.0 * self.dashed_frames / n, 2),
            "mean_confidence": round(self.sum_conf / n, 3),
            "mean_speed_mps": round(self.sum_speed_mps / n, 3),
            "max_speed_mps": round(self.max_speed_mps, 3),
            "total_frames": self.total_frames,
        }


def render_minimap(
    track: Track,
    vehicle: Vehicle,
    trail_xy: List[Tuple[float, float]],
    size_px: int = 210,
    theme_name: str = "white_board1",
) -> np.ndarray:
    """Render top-down PiP minimap for human diagnostics ONLY."""
    bg = (78, 80, 82)
    board_col = (224, 226, 228) if theme_name != "pink_real" else (150, 128, 178)
    mini = np.full((size_px, size_px, 3), bg, dtype=np.uint8)

    xs = [p[0] for p in track.centerline]
    ys = [p[1] for p in track.centerline]
    pad_m = max(0.11, track.width * 1.1)
    x0, x1 = min(xs) - pad_m, max(xs) + pad_m
    y0, y1 = min(ys) - pad_m, max(ys) + pad_m
    span = max(x1 - x0, y1 - y0, 1e-3)
    cx_w = 0.5 * (x0 + x1)
    cy_w = 0.5 * (y0 + y1)
    scale = (size_px - 24) / span

    def to_px(wx: float, wy: float) -> Tuple[int, int]:
        return (
            int(round(size_px / 2 + (wx - cx_w) * scale)),
            int(round(size_px / 2 - (wy - cy_w) * scale)),
        )

    # Board background rectangle
    cv2.rectangle(mini, to_px(x0, y1), to_px(x1, y0), board_col, -1)

    for side in (-1.0, +1.0):
        pts = np.array([to_px(*p) for p in track.boundary_points(side)], np.int32)
        cv2.polylines(mini, [pts], True, (30, 30, 30), 2, cv2.LINE_AA)

    cl = track.centerline
    for i in range(0, len(cl), 4):
        cv2.line(mini, to_px(*cl[i]), to_px(*cl[(i + 1) % len(cl)]), (90, 90, 90), 1)

    # Start/finish line
    sx, sy, sh = track.sample(0.0)
    nx, ny = -math.sin(sh), math.cos(sh)
    hw = track.width * 0.65
    cv2.line(
        mini,
        to_px(sx - nx * hw, sy - ny * hw),
        to_px(sx + nx * hw, sy + ny * hw),
        (60, 220, 60),
        3,
    )

    # Driven trail (orange-red)
    if len(trail_xy) >= 2:
        pts_t = np.array([to_px(*p) for p in trail_xy], np.int32)
        cv2.polylines(mini, [pts_t], False, (0, 120, 255), 2, cv2.LINE_AA)

    # Vehicle dot + heading arrow
    vx, vy = vehicle.state.x, vehicle.state.y
    vh = vehicle.state.heading
    p_v = to_px(vx, vy)
    p_h = to_px(vx + 0.055 * math.cos(vh), vy + 0.055 * math.sin(vh))
    cv2.arrowedLine(mini, p_v, p_h, (0, 0, 240), 2, tipLength=0.45)
    cv2.circle(mini, p_v, 4, (0, 140, 255), -1)

    cv2.rectangle(mini, (0, 0), (size_px - 1, size_px - 1), (240, 240, 240), 2)
    return mini


def compose_pip_frame(
    overlay_bgr: np.ndarray,
    track: Track,
    vehicle: Vehicle,
    metrics: EvaluationMetrics,
    theme_name: str,
    latency_ms: int,
) -> np.ndarray:
    """Attach PiP minimap and lap/status box onto the FPV debug frame."""
    out = overlay_bgr.copy()
    h, w = out.shape[:2]
    mini_sz = max(140, min(220, int(w * 0.25)))
    mini = render_minimap(track, vehicle, metrics.trail_xy, size_px=mini_sz, theme_name=theme_name)
    mx0 = w - mini_sz - 10
    my0 = 44
    if my0 + mini_sz + 52 < h:
        out[my0 : my0 + mini_sz, mx0 : mx0 + mini_sz] = mini
        info_y = my0 + mini_sz + 4
        cv2.rectangle(out, (mx0, info_y), (mx0 + mini_sz, info_y + 44), (18, 18, 18), -1)
        cv2.putText(
            out,
            f"LAPS: {metrics.laps} | OFF: {metrics.off_track_events} | {metrics.sim_time_s:.1f}s",
            (mx0 + 6, info_y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (90, 255, 90),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"{theme_name} | {latency_ms}ms",
            (mx0 + 6, info_y + 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
    return out


def run_simulation(
    track_name: str = "board1",
    theme: str = "white_board1",
    latency_ms: int = 0,
    duration_s: float = 20.0,
    control_hz: float = 30.0,
    headless: bool = True,
    save_dir: Optional[str] = None,
    noise_std: float = 2.0,
    cruise_speed_mps: float = 0.34,
) -> dict:
    """Run closed-loop autonomous simulation and return summary metrics."""
    track = make_board1_track() if track_name == "board1" else make_track()
    sx, sy, sh = track.sample(0.0)
    vehicle = Vehicle(x=sx, y=sy, heading=sh)
    sim_time = [0.0]

    cam_params = CameraParams(
        theme=theme,
        latency_s=latency_ms / 1000.0,
        noise_std=noise_std,
    )
    camera = SimCameraSource(
        track=track,
        vehicle_state_fn=lambda: (vehicle.state.x, vehicle.state.y, vehicle.state.heading),
        params=cam_params,
        time_fn=lambda: sim_time[0],
    )
    detector = ClassicalLaneDetector(DetectorConfig())
    controller = PurePursuitController(
        PurePursuitConfig(cruise_speed_mps=cruise_speed_mps)
    )
    actuator = SimActuatorSink(vehicle)
    metrics = EvaluationMetrics(track=track)

    control_dt = 1.0 / control_hz
    steps_per_frame = max(1, int(round(control_dt / PHYSICS_DT)))
    max_frames = int(math.ceil(duration_s * control_hz))

    csv_rows: List[dict] = []
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    snap_indices = {
        0,
        max(1, max_frames // 5),
        max(1, (2 * max_frames) // 5),
        max(1, (3 * max_frames) // 5),
        max(1, (4 * max_frames) // 5),
    }

    def step_once() -> Tuple[np.ndarray, float]:
        # 1. Camera produces BGR image ONLY (zero ground truth leaked)
        frame = camera.capture()
        # 2. Perception processes image ONLY
        perception = detector.detect(frame)
        # 3. Controller receives perception (+ scalar speed + dt) ONLY
        cmd = controller.compute(perception, current_speed_mps=vehicle.state.speed, dt=control_dt)
        # 4. Actuator applies command to simulated vehicle dynamics
        actuator.send_command(cmd.steer, cmd.throttle, cmd.brake)
        for _ in range(steps_per_frame):
            actuator.step_physics(PHYSICS_DT)
            sim_time[0] += PHYSICS_DT
        # 5. Independent evaluator records ground truth (never fed back)
        lat_err_m = metrics.update(
            sim_time_s=sim_time[0],
            x=vehicle.state.x,
            y=vehicle.state.y,
            speed_mps=vehicle.state.speed,
            perception_valid=perception.valid,
            perception_conf=perception.confidence,
            dashed_detected=perception.dashed_detected,
            heading=vehicle.state.heading,
        )
        csv_rows.append(
            {
                "frame": frame.frame_index,
                "time_s": round(sim_time[0], 4),
                "x_m": round(vehicle.state.x, 4),
                "y_m": round(vehicle.state.y, 4),
                "true_lat_err_m": round(lat_err_m, 4),
                "speed_mps": round(vehicle.state.speed, 4),
                "cmd_steer": round(cmd.steer, 4),
                "cmd_throttle": round(cmd.throttle, 4),
                "perc_valid": int(perception.valid),
                "perc_conf": round(perception.confidence, 3),
                "perc_status": perception.status,
                "dashed": int(perception.dashed_detected),
                "mode": cmd.mode,
            }
        )
        dbg = render_debug_overlay(
            frame.image,
            perception,
            show_mask_inset=True,
            controller_label=f"PURE PURSUIT [{cmd.mode}]",
            steer_pct=cmd.steer * 100.0,
            speed_pct=100.0 * vehicle.state.speed / max(0.01, cruise_speed_mps),
        )
        pip = compose_pip_frame(dbg, track, vehicle, metrics, camera.params.theme, int(camera.params.latency_s * 1000))
        return pip, lat_err_m

    if headless:
        for i in range(max_frames):
            pip, _ = step_once()
            if save_dir and i in snap_indices:
                cv2.imwrite(os.path.join(save_dir, f"pip_frame_{i:04d}.jpg"), pip)
            if metrics.laps >= 1 and sim_time[0] > 2.0 and i >= max_frames // 2:
                # Keep running until duration or save final state at >= 1 lap
                if save_dir:
                    cv2.imwrite(os.path.join(save_dir, "pip_final.jpg"), pip)
                break
        if save_dir:
            # Save final top-down trajectory map + CSV + summary JSON
            traj = render_minimap(track, vehicle, metrics.trail_xy, size_px=520, theme_name=theme)
            cv2.imwrite(os.path.join(save_dir, "trajectory_topdown.png"), traj)
            with open(os.path.join(save_dir, "metrics.csv"), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)
            summary = metrics.summary()
            summary["track"] = track_name
            summary["theme"] = theme
            summary["latency_ms"] = latency_ms
            if track_name == "board1":
                summary["board_evidence"] = board1_metadata()["evidence_status"]
            with open(os.path.join(save_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            return summary
    else:
        import pygame

        pygame.init()
        screen = pygame.display.set_mode((camera._image_w, camera._image_h))
        pygame.display.set_caption("Ex4 Autonomous RC Simulator (PiP — Vision Only)")
        clock = pygame.time.Clock()
        paused = False
        running = True
        latencies = [0, 100, 200]
        lat_idx = latencies.index(latency_ms) if latency_ms in latencies else 0

        last_pip = None
        while running:
            step_now = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_n:
                        step_now = True
                    elif event.key == pygame.K_1:
                        camera.set_theme("white_board1")
                    elif event.key == pygame.K_2:
                        camera.set_theme("pink_real")
                    elif event.key == pygame.K_3:
                        camera.set_theme("clean")
                    elif event.key == pygame.K_l:
                        lat_idx = (lat_idx + 1) % len(latencies)
                        camera.params.latency_s = latencies[lat_idx] / 1000.0
                        camera.reset_latency_buffer()
                    elif event.key == pygame.K_r:
                        sx, sy, sh = track.sample(0.0)
                        vehicle = Vehicle(x=sx, y=sy, heading=sh)
                        actuator = SimActuatorSink(vehicle)
                        camera._vehicle_state_fn = lambda: (vehicle.state.x, vehicle.state.y, vehicle.state.heading)
                        camera.reset_latency_buffer()
                        detector.reset()
                        controller.reset()
                        metrics = EvaluationMetrics(track=track)
                        sim_time[0] = 0.0

            if not paused or step_now or last_pip is None:
                last_pip, _ = step_once()

            rgb = cv2.cvtColor(last_pip, cv2.COLOR_BGR2RGB)
            surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
            screen.blit(surf, (0, 0))
            pygame.display.flip()
            clock.tick(int(control_hz))
        pygame.quit()

    summary = metrics.summary()
    summary["track"] = track_name
    summary["theme"] = theme
    summary["latency_ms"] = latency_ms
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Ex4 Autonomous Closed-Loop RC Simulator")
    parser.add_argument("--track", choices=["board1", "generic"], default="board1")
    parser.add_argument("--theme", choices=["white_board1", "pink_real", "clean"], default="white_board1")
    parser.add_argument("--latency-ms", type=int, default=0)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--speed", type=float, default=0.34, help="Target cruise speed (m/s)")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()

    summary = run_simulation(
        track_name=args.track,
        theme=args.theme,
        latency_ms=args.latency_ms,
        duration_s=args.duration,
        headless=args.headless,
        save_dir=args.save_dir,
        cruise_speed_mps=args.speed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
