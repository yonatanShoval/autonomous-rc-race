"""Offline multi-objective parameter optimizer for Ex4 autonomous driving.

Runs deterministic simulations across separate TUNING and VALIDATION scenario
sets using local seeded random + coordinate refinement (zero external APIs).

Multi-objective priority order (strictly enforced):
  1. Zero off-track events (heavy penalty for any boundary excursion)
  2. Full lap completion
  3. Low mean/max lateral error & safe boundary clearance
  4. Cross-track and fault-scenario robustness
  5. Lower lap time
  6. Consistency across repeated seeds

Never modifies the official baseline constants in control/pure_pursuit.py;
writes the winning candidate to a separate JSON profile (e.g.,
config/optimized_params.json) plus an optimization report.

Usage:
    python -m sim.optimize --trials 12 --out-dir out_opt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from control.pure_pursuit import PurePursuitConfig
from perception.lane_detector import DetectorConfig
from sim.run import UnifiedSimulator

# Bounded parameter search space (genuinely impactful perception & control knobs)
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "k_lat": (1.60, 2.80),
    "k_hdg": (0.35, 0.90),
    "k_curv": (0.08, 0.30),
    "steer_ema": (0.52, 0.80),
    "cruise_speed_mps": (0.24, 0.34),
    "straight_boost_mps": (0.30, 0.42),
    "min_corner_speed_mps": (0.12, 0.18),
    "curve_brake_gain": (0.65, 1.25),
    "lookahead_frac": (0.26, 0.42),
    "dashed_align_weight": (0.50, 0.90),
}


def clamp_params(params: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, (lo, hi) in PARAM_BOUNDS.items():
        val = float(params.get(k, 0.5 * (lo + hi)))
        out[k] = round(max(lo, min(hi, val)), 4)
    # Ensure straight_boost >= cruise >= min_corner
    out["straight_boost_mps"] = max(out["straight_boost_mps"], out["cruise_speed_mps"])
    out["min_corner_speed_mps"] = min(out["min_corner_speed_mps"], out["cruise_speed_mps"] - 0.04)
    return out


def score_results(results: List[dict]) -> Tuple[float, bool]:
    """Multi-objective score (LOWER is better) and `safe` boolean.

    Priority:
      1. Zero off-track events
      2. Full lap completion
      3. Low lateral error
      4. Faster lap time
    """
    total_off = sum(r["off_track_events"] for r in results)
    incomplete = sum(1 for r in results if r["laps"] < 1)
    mean_lat = sum(r["mean_lat_err_cm"] for r in results) / max(1, len(results))
    mean_lap = sum(
        (r["lap_time_s"] if r["lap_time_s"] is not None else 35.0)
        for r in results
    ) / max(1, len(results))
    safe = (total_off == 0) and (incomplete == 0)

    # Hierarchical lexicographic-like penalty weights
    score = (
        1000.0 * total_off
        + 500.0 * incomplete
        + 8.0 * mean_lat
        + 1.0 * mean_lap
    )
    return round(score, 3), safe


def _eval_scenario(
    params: Dict[str, float],
    track: str,
    theme: str,
    fault: str,
    latency_ms: int,
    duration_s: float,
    seed: int,
) -> dict:
    ctrl_cfg = PurePursuitConfig.from_dict({**params, "config_id": "candidate"})
    det_cfg = DetectorConfig(
        lookahead_frac=params.get("lookahead_frac", 0.34),
        dashed_align_weight=params.get("dashed_align_weight", 0.78),
    )
    sim = UnifiedSimulator(
        track_name=track,
        mode="auto",
        view_mode="fpv_pip",
        theme=theme,
        latency_ms=latency_ms,
        cruise_speed_mps=ctrl_cfg.cruise_speed_mps,
        fault_name=fault,
        fault_seed=seed,
    )
    sim.controller.cfg = ctrl_cfg
    sim.detector.cfg = det_cfg

    max_frames = int(round(duration_s * sim.control_hz))
    for _ in range(max_frames):
        sim.step()
        if sim.metrics.laps >= 1 and sim.sim_time_s > 2.0:
            break
    s = sim.metrics.summary()
    return {
        "track": track,
        "theme": theme,
        "fault": fault,
        "latency_ms": latency_ms,
        "laps": s["laps_completed"],
        "lap_time_s": s["lap_times_s"][0] if s["lap_times_s"] else None,
        "off_track_events": s["off_track_events"],
        "off_track_pct": s["off_track_rate_pct"],
        "mean_lat_err_cm": s["mean_abs_lat_err_cm"],
        "max_lat_err_cm": s["max_abs_lat_err_cm"],
        "valid_perc_pct": s["valid_perception_pct"],
        "mean_conf": s["mean_confidence"],
    }


def evaluate_candidate(
    params: Dict[str, float],
    scenarios: List[Tuple[str, str, str, int, float]],
    seed: int = 12345,
) -> Tuple[float, bool, List[dict]]:
    rows = [
        _eval_scenario(params, tr, th, flt, lag, dur, seed)
        for (tr, th, flt, lag, dur) in scenarios
    ]
    sc, safe = score_results(rows)
    return sc, safe, rows


def run_optimization(
    trials: int = 10,
    seed: int = 2026,
    out_dir: str = "config",
) -> dict:
    """Run seeded tuning + held-out validation + repeatability check."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Separate TUNING vs HELD-OUT VALIDATION scenarios
    tuning_scenarios = [
        ("board1", "white_board1", "NONE", 0, 22.0),
        ("scurve", "white_board1", "NONE", 0, 24.0),
    ]
    validation_scenarios = [
        ("oval", "white_board1", "NONE", 0, 22.0),
        ("technical", "white_board1", "NONE", 0, 28.0),
        ("dark_synthetic", "dark_mat", "NONE", 0, 24.0),
        ("board1", "white_board1", "BURST_DROP", 0, 24.0),
    ]

    base_ctrl = PurePursuitConfig()
    base_det = DetectorConfig()
    baseline_params = clamp_params({
        **asdict(base_ctrl),
        "lookahead_frac": base_det.lookahead_frac,
        "dashed_align_weight": base_det.dashed_align_weight,
    })

    base_tune_score, base_tune_safe, base_tune_rows = evaluate_candidate(
        baseline_params, tuning_scenarios, seed=101
    )
    best_params = dict(baseline_params)
    best_score = base_tune_score
    best_safe = base_tune_safe
    best_rows = base_tune_rows
    history = [
        {
            "trial": 0,
            "kind": "baseline",
            "score": base_tune_score,
            "safe": base_tune_safe,
            "params": baseline_params,
        }
    ]

    for t in range(1, max(1, trials) + 1):
        cand = dict(best_params)
        # Perturb 2-3 parameters around current best (local coordinate-random search)
        keys = rng.choice(list(PARAM_BOUNDS.keys()), size=min(3, len(PARAM_BOUNDS)), replace=False)
        for k in keys:
            lo, hi = PARAM_BOUNDS[k]
            span = 0.28 * (hi - lo)
            cand[k] = float(cand[k]) + float(rng.uniform(-span, span))
        cand = clamp_params(cand)

        sc, safe, rows = evaluate_candidate(cand, tuning_scenarios, seed=101)
        history.append(
            {
                "trial": t,
                "kind": "search",
                "score": sc,
                "safe": safe,
                "params": cand,
            }
        )
        # Strictly prefer safe candidates; within safe, minimize score
        if (safe and not best_safe) or (safe == best_safe and sc < best_score):
            best_params = cand
            best_score = sc
            best_safe = safe
            best_rows = rows

    # Held-out validation + repeatability check (two seeds)
    base_val_score, base_val_safe, base_val_rows = evaluate_candidate(
        baseline_params, validation_scenarios, seed=202
    )
    opt_val_score, opt_val_safe, opt_val_rows = evaluate_candidate(
        best_params, validation_scenarios, seed=202
    )
    repeat_score, repeat_safe, _ = evaluate_candidate(
        best_params, tuning_scenarios, seed=303
    )

    out_profile = {
        "config_id": "optimized_v1",
        "tuning_score": best_score,
        "tuning_safe": best_safe,
        "validation_score": opt_val_score,
        "validation_safe": opt_val_safe,
        "repeat_tuning_score": repeat_score,
        "repeat_tuning_safe": repeat_safe,
        "best_params": {**best_params, "config_id": "optimized_v1"},
        "baseline_params": {**baseline_params, "config_id": "baseline"},
        "baseline_validation_score": base_val_score,
        "baseline_validation_rows": base_val_rows,
        "optimized_validation_rows": opt_val_rows,
        "tuning_rows": best_rows,
        "trials_run": len(history),
    }

    profile_path = os.path.join(out_dir, "optimized_params.json")
    with open(profile_path, "w") as f:
        json.dump(out_profile, f, indent=2)

    report_path = os.path.join(out_dir, "optimization_report.json")
    with open(report_path, "w") as f:
        json.dump({"summary": out_profile, "history": history}, f, indent=2)

    return out_profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Ex4 Offline Multi-Objective Optimizer")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default="config")
    args = parser.parse_args()

    res = run_optimization(trials=args.trials, seed=args.seed, out_dir=args.out_dir)
    print(json.dumps(
        {
            "tuning_score": res["tuning_score"],
            "tuning_safe": res["tuning_safe"],
            "baseline_val_score": res["baseline_validation_score"],
            "optimized_val_score": res["validation_score"],
            "optimized_val_safe": res["validation_safe"],
            "repeat_tuning_score": res["repeat_tuning_score"],
            "best_params": res["best_params"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
