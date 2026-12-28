"""Offline real-FPV video processor: overlay MP4 + <time, frame, wheel, speed> CSV.

Uses the exact same RecordedVideoCameraSource -> ClassicalLaneDetector ->
PurePursuitController pipeline as the live autonomous loop.

Outputs per video:
- Annotated MP4 at the original video's exact FPS and resolution, showing:
  - Yellow estimated centerline path
  - Cyan detected lane corridor & boundaries
  - Orange lookahead target
  - Wheel % (50% = straight, >50% = right, <50% = left, matching Ex4 spec)
    and Speed % controls
- CSV file with columns: time,frame,wheel,speed at the original video frame rate
- Summary JSON with detection rate, dashed-line rate, confidence, and latency ms

Usage:
    python -m sim.process_video --input path/to/4.mp4 --out-dir out_dir
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Optional

import cv2

from control.pure_pursuit import PurePursuitConfig, PurePursuitController
from perception.lane_detector import (
    ClassicalLaneDetector,
    DetectorConfig,
    render_debug_overlay,
)
from sim.video_source import RecordedVideoCameraSource


def steer_to_wheel_pct(steer: float) -> float:
    """Convert internal steer [-1, +1] (+ = left) to Ex4 Wheel % [0, 100].

    Ex4 convention: 50% = forward, >50% (e.g. 55%) = right, <50% = left.
    """
    pct = 50.0 - 50.0 * max(-1.0, min(1.0, steer))
    return round(max(0.0, min(100.0, pct)), 2)


def process_video_file(
    video_path: str,
    out_dir: str,
    save_video: bool = True,
    save_sample_frames: bool = True,
    cruise_speed_mps: float = 0.34,
) -> dict:
    """Process an MP4 through perception + control and export overlay + CSV."""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]

    detector = ClassicalLaneDetector(DetectorConfig())
    controller = PurePursuitController(
        PurePursuitConfig(cruise_speed_mps=cruise_speed_mps)
    )

    with RecordedVideoCameraSource(video_path, loop=False) as src:
        fps = src.fps() or 25.0
        dt = 1.0 / fps
        total_frames = src.frame_count()

        writer: Optional[cv2.VideoWriter] = None
        csv_path = os.path.join(out_dir, f"{stem}_controls.csv")
        overlay_path = os.path.join(out_dir, f"{stem}_overlay.mp4")

        rows = []
        valid_count = 0
        dashed_count = 0
        conf_sum = 0.0
        proc_ms_sum = 0.0
        est_speed = cruise_speed_mps * 0.7

        sample_indices = set()
        if total_frames and total_frames > 10:
            sample_indices = {
                int(total_frames * 0.10),
                int(total_frames * 0.40),
                int(total_frames * 0.75),
            }

        while True:
            try:
                frame = src.capture()
            except EOFError:
                break

            h, w = frame.image.shape[:2]
            if save_video and writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(overlay_path, fourcc, fps, (w, h))

            perception = detector.detect(frame)
            cmd = controller.compute(perception, current_speed_mps=est_speed, dt=dt)
            est_speed = 0.85 * est_speed + 0.15 * cmd.target_speed_mps

            wheel_pct = steer_to_wheel_pct(cmd.steer)
            speed_pct = round(
                max(0.0, min(100.0, 100.0 * cmd.target_speed_mps / max(0.01, cruise_speed_mps))),
                2,
            )
            t_sec = (
                frame.timestamp_seconds
                if frame.timestamp_seconds is not None
                else frame.frame_index * dt
            )

            rows.append(
                {
                    "time": round(t_sec, 4),
                    "frame": frame.frame_index,
                    "wheel": wheel_pct,
                    "speed": speed_pct,
                }
            )

            if perception.valid:
                valid_count += 1
            if perception.dashed_detected:
                dashed_count += 1
            conf_sum += perception.confidence
            proc_ms_sum += perception.processing_ms

            vis = render_debug_overlay(
                frame.image,
                perception,
                show_mask_inset=True,
                controller_label=f"REAL FPV [{cmd.mode}]",
                steer_pct=None,
                speed_pct=None,
            )
            # Draw Ex4 Wheel% / Speed% HUD box matching assignment example
            box_w, box_h = 205, 56
            bx0 = (w - box_w) // 2
            by0 = h - box_h - 10
            cv2.rectangle(vis, (bx0, by0), (bx0 + box_w, by0 + box_h), (25, 25, 25), -1)
            cv2.putText(
                vis,
                f"Wheel: {wheel_pct:.0f}%",
                (bx0 + 16, by0 + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (100, 245, 110),
                2,
            )
            cv2.putText(
                vis,
                f"Speed: {speed_pct:.0f}%",
                (bx0 + 16, by0 + 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (100, 245, 110),
                2,
            )

            if writer is not None:
                writer.write(vis)
            if save_sample_frames and frame.frame_index in sample_indices:
                cv2.imwrite(
                    os.path.join(out_dir, f"{stem}_sample_{frame.frame_index:04d}.jpg"),
                    vis,
                )

        if writer is not None:
            writer.release()

        with open(csv_path, "w", newline="") as f:
            w_csv = csv.DictWriter(f, fieldnames=["time", "frame", "wheel", "speed"])
            w_csv.writeheader()
            w_csv.writerows(rows)

    n = max(1, len(rows))
    summary = {
        "video": os.path.basename(video_path),
        "fps": round(fps, 3),
        "frames_processed": len(rows),
        "valid_perception_pct": round(100.0 * valid_count / n, 2),
        "dashed_detect_pct": round(100.0 * dashed_count / n, 2),
        "mean_confidence": round(conf_sum / n, 3),
        "mean_processing_ms": round(proc_ms_sum / n, 2),
        "csv_path": csv_path,
        "overlay_video_path": overlay_path if save_video else None,
    }
    with open(os.path.join(out_dir, f"{stem}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Process real FPV video -> overlay + CSV")
    parser.add_argument("--input", required=True, help="Path to input MP4 video")
    parser.add_argument("--out-dir", required=True, help="Directory for overlay MP4 & CSV")
    parser.add_argument("--no-video", action="store_true", help="Skip writing overlay MP4")
    args = parser.parse_args()

    summary = process_video_file(
        args.input,
        args.out_dir,
        save_video=not args.no_video,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
