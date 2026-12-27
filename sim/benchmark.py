"""Repeatable deterministic benchmark suite for the unified Ex4 simulator (WP5).

Evaluates:
- Multiple tracks (board1, oval, technical, scurve, narrow)
- Multiple speed limits
- Normal camera vs single drop, burst drop, latency (170 ms), overexposure,
  motion blur, and partial occlusion

Records:
- Lap time, avg & max speed, off-track events & rate, lane detection %,
  frame-loss recovery count & mean recovery time, mean perception confidence,
  cornering stability (mean/max lateral error), and safety interventions.

Usage:
    python -m sim.benchmark --out-dir scratch_bench
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List

from sim.run import UnifiedSimulator


def acceptance_flags(
    laps: int, off_track_events: int, min_clearance_cm: float | None
) -> dict:
    """Explicit closed-loop reliability criteria for one scenario.

    A scenario passes only when it completes at least one lap, has zero
    full-footprint off-track events, and has a verified positive minimum
    footprint clearance. Missing clearance data is a failure, not a pass.
    """
    lap_completed = laps >= 1
    zero_off_track = off_track_events == 0
    positive_clearance = min_clearance_cm is not None and min_clearance_cm > 0.0
    passed = bool(lap_completed and zero_off_track and positive_clearance)
    reasons = []
    if not lap_completed:
        reasons.append("lap_not_completed")
    if not zero_off_track:
        reasons.append(f"off_track_events={off_track_events}")
    if not positive_clearance:
        reasons.append("min_clearance_not_positive")
    return {
        "lap_completed": lap_completed,
        "passed": passed,
        "acceptance_reason": ";".join(reasons) if reasons else "ok",
    }


def run_scenario(
    name: str,
    track: str = "board1",
    speed: float = 0.30,
    fault: str = "NONE",
    latency_ms: int = 0,
    duration_s: float = 24.0,
    seed: int = 12345,
) -> Dict:
    sim = UnifiedSimulator(
        track_name=track,
        mode="auto",
        view_mode="fpv_pip",
        theme="white_board1",
        latency_ms=latency_ms,
        cruise_speed_mps=speed,
        fault_name=fault,
        fault_seed=seed,
    )
    max_frames = int(math.ceil(duration_s * sim.control_hz))
    recovery_times: List[float] = []
    outage_start: float | None = None

    for _ in range(max_frames):
        sim.step()
        assert sim.last_perception is not None
        if not sim.last_perception.valid:
            if outage_start is None:
                outage_start = sim.sim_time_s
        else:
            if outage_start is not None:
                recovery_times.append(sim.sim_time_s - outage_start)
                outage_start = None
        if sim.metrics.laps >= 1 and sim.sim_time_s > 2.0:
            break

    s = sim.metrics.summary()
    flags = acceptance_flags(
        s["laps_completed"], s["off_track_events"], s["min_footprint_clearance_cm"]
    )
    return {
        "scenario": name,
        "track": track,
        "cruise_mps": speed,
        "fault": fault,
        "latency_ms": latency_ms,
        "laps": s["laps_completed"],
        "lap_time_s": s["lap_times_s"][0] if s["lap_times_s"] else None,
        "sim_time_s": s["sim_time_s"],
        "mean_speed_mps": s["mean_speed_mps"],
        "max_speed_mps": s["max_speed_mps"],
        "off_track_events": s["off_track_events"],
        "off_track_pct": s["off_track_rate_pct"],
        "min_clearance_cm": s["min_footprint_clearance_cm"],
        "mean_lat_err_cm": s["mean_abs_lat_err_cm"],
        "max_lat_err_cm": s["max_abs_lat_err_cm"],
        "valid_perc_pct": s["valid_perception_pct"],
        "mean_conf": s["mean_confidence"],
        "clean_laps": s["clean_laps"],
        "off_track_laps": s["off_track_laps"],
        "safety_interventions": sim.controller.safety_interventions,
        "recoveries": len(recovery_times),
        "mean_recovery_s": round(sum(recovery_times) / len(recovery_times), 3) if recovery_times else 0.0,
        "passed": flags["passed"],
        "acceptance_reason": flags["acceptance_reason"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ex4 Automated Benchmark Suite")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON/CSV/MD results")
    parser.add_argument("--quick", action="store_true", help="Run compact subset")
    parser.add_argument(
        "--only", default=None,
        help="Run only scenarios whose name contains this text (e.g. board1)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scenarios = [
        ("board1_normal_028", "board1", 0.28, "NONE", 0, 22.0),
        ("board1_fast_036", "board1", 0.36, "NONE", 0, 22.0),
        ("oval_normal_034", "oval", 0.34, "NONE", 0, 22.0),
        ("technical_normal_028", "technical", 0.28, "NONE", 0, 28.0),
        ("scurve_normal_030", "scurve", 0.30, "NONE", 0, 24.0),
        ("narrow_normal_026", "narrow", 0.26, "NONE", 0, 26.0),
        ("board1_single_drop", "board1", 0.28, "SINGLE_DROP", 0, 24.0),
        ("board1_burst_drop", "board1", 0.28, "BURST_DROP", 0, 24.0),
        ("board1_long_burst", "board1", 0.28, "LONG_BURST_DROP", 0, 24.0),
        ("board1_overexposed", "board1", 0.28, "OVEREXPOSED", 0, 24.0),
        ("board1_underexposed", "board1", 0.28, "UNDEREXPOSED", 0, 24.0),
        ("board1_gradual_light", "board1", 0.28, "GRADUAL_LIGHTING", 0, 24.0),
        ("board1_motion_blur", "board1", 0.28, "MOTION_BLUR", 0, 24.0),
        ("board1_occlusion", "board1", 0.28, "OCCLUSION", 0, 24.0),
        # 170 ms latency completes a safe lap at ~24.6 s; allow 30 s so the
        # scenario measures tracking quality instead of timing out first.
        ("board1_latency_170ms", "board1", 0.26, "NONE", 170, 30.0),
        ("board1_combined_fault", "board1", 0.26, "COMBINED_FAULT", 0, 24.0),
    ]
    if args.quick:
        scenarios = scenarios[:6]
    if args.only:
        scenarios = [sc for sc in scenarios if args.only in sc[0]]
        if not scenarios:
            parser.error(f"No scenarios match --only {args.only!r}")

    results = []
    for sc in scenarios:
        res = run_scenario(*sc)
        results.append(res)
        print(json.dumps(res))

    json_path = os.path.join(args.out_dir, "benchmark_results.json")
    csv_path = os.path.join(args.out_dir, "benchmark_results.csv")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
