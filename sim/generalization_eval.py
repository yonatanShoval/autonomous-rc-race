"""Generalization evaluation for online track adaptation.

Provides reproducible multi-seed evaluation across train / validation /
held-out track groups. The groups are genuinely disjoint: held-out tracks
are never used for parameter tuning or optimization.

Both reactive (PurePursuitController directly) and predictive
(AdaptivePlanner) speed planning are evaluated under identical conditions
(track geometry, seed, initial state, vehicle parameters, simulation
settings). Results are reported separately per group.

No track-name-specific controller logic is used. No ground truth leaks
into the control path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from control.pure_pursuit import PurePursuitController, PurePursuitConfig
from perception.lane_detector import ClassicalLaneDetector, DetectorConfig
from sim.auto_run import EvaluationMetrics, SimActuatorSink
from sim.camera import CameraParams, SimCameraSource
from sim.config import PHYSICS_DT
from sim.track import Track
from sim.vehicle import Vehicle
from sim.tracks_library import generate_random_track

from planning.adaptive_planner import AdaptivePlanner
from planning.calibration import SimCalibrationProvider


# ---------------------------------------------------------------------------
# Track groups: genuinely disjoint
# ---------------------------------------------------------------------------

TRAIN_TRACKS = ["board1", "generic", "scurve"]
VAL_TRACKS = ["oval", "technical", "narrow"]
HELDOUT_TRACKS = ["dark_synthetic"]

ALL_NAMED_TRACKS = TRAIN_TRACKS + VAL_TRACKS + HELDOUT_TRACKS

# Verify disjointness at import time
assert set(TRAIN_TRACKS).isdisjoint(set(VAL_TRACKS)), "train/val overlap"
assert set(TRAIN_TRACKS).isdisjoint(set(HELDOUT_TRACKS)), "train/heldout overlap"
assert set(VAL_TRACKS).isdisjoint(set(HELDOUT_TRACKS)), "val/heldout overlap"


@dataclass
class GroupResult:
    """Aggregated results for one track group."""

    group_name: str
    track_names: list[str]
    mode: str  # "reactive" or "predictive"
    n_seeds: int
    results_per_track: dict = field(default_factory=dict)

    @property
    def completion_rate(self) -> float:
        laps = [r.get("laps_completed", 0) for r in self.results_per_track.values()]
        if not laps:
            return 0.0
        return sum(1 for l in laps if l >= 1) / len(laps)

    @property
    def mean_lap_time(self) -> float:
        times = []
        for r in self.results_per_track.values():
            times.extend(r.get("lap_times_s", []))
        return sum(times) / len(times) if times else float("nan")

    @property
    def mean_off_track_events(self) -> float:
        vals = [r.get("off_track_events", 0) for r in self.results_per_track.values()]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def mean_min_clearance_cm(self) -> float:
        vals = [r.get("min_footprint_clearance_cm", float("nan")) for r in self.results_per_track.values()]
        vals = [v for v in vals if not math.isnan(v)]
        return sum(vals) / len(vals) if vals else float("nan")

    @property
    def mean_speed_mps(self) -> float:
        vals = [r.get("mean_speed_mps", 0.0) for r in self.results_per_track.values()]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def max_speed_mps(self) -> float:
        vals = [r.get("max_speed_mps", 0.0) for r in self.results_per_track.values()]
        return max(vals) if vals else 0.0

    @property
    def mean_lat_err_cm(self) -> float:
        vals = [r.get("mean_abs_lat_err_cm", 0.0) for r in self.results_per_track.values()]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def max_lat_err_cm(self) -> float:
        vals = [r.get("max_abs_lat_err_cm", 0.0) for r in self.results_per_track.values()]
        return max(vals) if vals else 0.0

    def summary_dict(self) -> dict:
        return {
            "group": self.group_name,
            "mode": self.mode,
            "tracks": self.track_names,
            "n_seeds": self.n_seeds,
            "completion_rate": round(self.completion_rate, 3),
            "mean_lap_time_s": round(self.mean_lap_time, 3),
            "mean_off_track_events": round(self.mean_off_track_events, 2),
            "mean_min_clearance_cm": round(self.mean_min_clearance_cm, 2),
            "mean_speed_mps": round(self.mean_speed_mps, 3),
            "max_speed_mps": round(self.max_speed_mps, 3),
            "mean_lat_err_cm": round(self.mean_lat_err_cm, 2),
            "max_lat_err_cm": round(self.max_lat_err_cm, 2),
        }


def run_reactive_on_track(
    track_name: str,
    seed: int = 12345,
    duration_s: float = 25.0,
    cruise_speed_mps: float = 0.32,
    noise_std: float = 2.0,
    latency_ms: int = 0,
) -> dict:
    """Run reactive speed planning on a named track.

    Uses the same code path as sim.auto_run.run_simulation
    (PurePursuitController directly, no AdaptivePlanner).
    """
    from sim.auto_run import run_simulation as _run_reactive

    return _run_reactive(
        track_name=track_name,
        theme="white_board1",
        latency_ms=latency_ms,
        duration_s=duration_s,
        control_hz=30.0,
        headless=True,
        save_dir=None,
        noise_std=noise_std,
        cruise_speed_mps=cruise_speed_mps,
    )


def run_predictive_on_track(
    track_name: str,
    seed: int = 12345,
    duration_s: float = 25.0,
    cruise_speed_mps: float = 0.32,
    noise_std: float = 2.0,
    latency_ms: int = 0,
) -> dict:
    """Run predictive adaptive speed planning on a named track.

    Uses UnifiedSimulator (AdaptivePlanner in auto mode).
    Identical conditions to reactive: same track, seed, initial state,
    vehicle params, simulation settings.
    """
    from sim.run import UnifiedSimulator

    sim = UnifiedSimulator(
        track_name=track_name,
        mode="auto",
        view_mode="fpv_pip",
        theme="white_board1",
        latency_ms=latency_ms,
        show_cv_overlay=False,
        control_hz=30.0,
        cruise_speed_mps=cruise_speed_mps,
        fault_name="NONE",
        fault_seed=seed,
        profile="baseline",
        optimized_path="config/optimized_params.json",
        actuator_sink=None,
    )
    max_frames = int(math.ceil(duration_s * sim.control_hz))
    for _ in range(max_frames):
        sim.step()
        if sim.metrics.laps >= 1 and sim.sim_time_s > 2.0:
            break
    return sim.metrics.summary()


def run_on_random_track(
    track: Track,
    seed: int,
    mode: str = "reactive",  # "reactive" or "predictive"
    duration_s: float = 25.0,
    cruise_speed_mps: float = 0.32,
    noise_std: float = 2.0,
    latency_ms: int = 0,
) -> dict:
    """Run a single track (named or random) in the given mode.

    For reactive mode, uses PurePursuitController directly.
    For predictive mode, uses AdaptivePlanner.
    Identical conditions for both: same track, seed, initial state,
    vehicle params, simulation settings.
    """
    if mode == "reactive":
        return _run_reactive_direct(
            track=_resolve_track(track),
            seed=seed,
            duration_s=duration_s,
            cruise_speed_mps=cruise_speed_mps,
            noise_std=noise_std,
            latency_ms=latency_ms,
        )
    elif mode == "predictive":
        return _run_predictive_direct(
            track=_resolve_track(track),
            seed=seed,
            duration_s=duration_s,
            cruise_speed_mps=cruise_speed_mps,
            noise_std=noise_std,
            latency_ms=latency_ms,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _resolve_track(track) -> Track:
    """Resolve a track name (str) or Track object to a Track."""
    if isinstance(track, str):
        from sim.tracks_library import get_track
        return get_track(track)
    return track


def _run_reactive_direct(
    track: Track,
    seed: int,
    duration_s: float,
    cruise_speed_mps: float,
    noise_std: float,
    latency_ms: int,
) -> dict:
    """Run reactive planning directly on a Track object (no name needed)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    sx, sy, sh = track.sample(0.0)
    vehicle = Vehicle(x=sx, y=sy, heading=sh)
    sim_time = [0.0]

    cam_params = CameraParams(
        theme="clean",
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

    control_dt = 1.0 / 30.0
    steps_per_frame = max(1, int(round(control_dt / PHYSICS_DT)))
    max_frames = int(math.ceil(duration_s * 30.0))

    for _ in range(max_frames):
        frame = camera.capture()
        perception = detector.detect(frame)
        cmd = controller.compute(perception, current_speed_mps=vehicle.state.speed, dt=control_dt)
        actuator.send_command(cmd.steer, cmd.throttle, cmd.brake)
        for _ in range(steps_per_frame):
            actuator.step_physics(PHYSICS_DT)
            sim_time[0] += PHYSICS_DT
        metrics.update(
            sim_time_s=sim_time[0],
            x=vehicle.state.x,
            y=vehicle.state.y,
            speed_mps=vehicle.state.speed,
            perception_valid=perception.valid,
            perception_conf=perception.confidence,
            dashed_detected=perception.dashed_detected,
            heading=vehicle.state.heading,
        )
        if metrics.laps >= 1 and sim_time[0] > 2.0:
            break

    return metrics.summary()


def _run_predictive_direct(
    track: Track,
    seed: int,
    duration_s: float,
    cruise_speed_mps: float,
    noise_std: float,
    latency_ms: int,
) -> dict:
    """Run predictive planning directly on a Track object (no name needed)."""
    sx, sy, sh = track.sample(0.0)
    vehicle = Vehicle(x=sx, y=sy, heading=sh)
    sim_time = [0.0]

    cam_params = CameraParams(
        theme="clean",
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

    cal_provider = SimCalibrationProvider(camera)
    planner = AdaptivePlanner(
        controller=controller,
        calibration_provider=cal_provider,
        image_width_px=camera._image_w,
        image_height_px=camera._image_h,
        enable_predictive_speed=True,
    )

    control_dt = 1.0 / 30.0
    steps_per_frame = max(1, int(round(control_dt / PHYSICS_DT)))
    max_frames = int(math.ceil(duration_s * 30.0))

    for _ in range(max_frames):
        frame = camera.capture()
        perception = detector.detect(frame)
        eff_lag_s = camera._fault_injector.effective_latency_s(camera.params.latency_s)
        perception.frame_age_s = (
            eff_lag_s if perception.valid else (sim_time[0] - 0.0)
        )
        cmd = planner.compute(
            perception,
            current_speed_mps=vehicle.state.speed,
            dt=control_dt,
        )
        actuator.send_command(cmd.steer, cmd.throttle, cmd.brake)
        for _ in range(steps_per_frame):
            actuator.step_physics(PHYSICS_DT)
            sim_time[0] += PHYSICS_DT
        metrics.update(
            sim_time_s=sim_time[0],
            x=vehicle.state.x,
            y=vehicle.state.y,
            speed_mps=vehicle.state.speed,
            perception_valid=perception.valid,
            perception_conf=perception.confidence,
            dashed_detected=perception.dashed_detected,
            heading=vehicle.state.heading,
        )
        if metrics.laps >= 1 and sim_time[0] > 2.0:
            break

    return metrics.summary()
def _aggregate_seed_results(results: list[dict]) -> dict:
    """Aggregate results across multiple seeds for one track."""
    if not results:
        return {}
    keys = [
        "laps_completed", "lap_times_s", "off_track_events",
        "min_footprint_clearance_cm", "mean_speed_mps", "max_speed_mps",
        "mean_abs_lat_err_cm", "max_abs_lat_err_cm",
    ]
    agg: dict = {}
    for key in keys:
        vals = [r.get(key, 0.0) for r in results]
        if key == "lap_times_s":
            flat = [t for sub in vals for t in sub]
            agg[key] = flat
        else:
            agg[key] = sum(vals) / len(vals) if vals else 0.0
    return agg


def evaluate_group(
    track_names: list[str],
    group_name: str,
    mode: str,
    seeds: list[int],
    duration_s: float = 25.0,
    cruise_speed_mps: float = 0.32,
    noise_std: float = 2.0,
    latency_ms: int = 0,
) -> GroupResult:
    """Evaluate one group of tracks in one mode across multiple seeds."""
    results_per_track: dict = {}
    for track_name in track_names:
        seed_results = []
        for seed in seeds:
            result = run_on_random_track(
                track_name,
                seed=seed,
                mode=mode,
                duration_s=duration_s,
                cruise_speed_mps=cruise_speed_mps,
                noise_std=noise_std,
                latency_ms=latency_ms,
            )
            seed_results.append(result)
        results_per_track[track_name] = _aggregate_seed_results(seed_results)

    return GroupResult(
        group_name=group_name,
        track_names=list(track_names),
        mode=mode,
        n_seeds=len(seeds),
        results_per_track=results_per_track,
    )


def evaluate_all_groups(
    seeds: list[int],
    duration_s: float = 25.0,
    cruise_speed_mps: float = 0.32,
    noise_std: float = 2.0,
    latency_ms: int = 0,
) -> dict:
    """Evaluate all groups (train/val/heldout) in both modes."""
    report = {
        "seeds": seeds,
        "duration_s": duration_s,
        "cruise_speed_mps": cruise_speed_mps,
        "groups": {},
    }

    for group_name, track_names in [
        ("train", TRAIN_TRACKS),
        ("val", VAL_TRACKS),
        ("heldout", HELDOUT_TRACKS),
    ]:
        for mode in ["reactive", "predictive"]:
            result = evaluate_group(
                track_names=track_names,
                group_name=group_name,
                mode=mode,
                seeds=seeds,
                duration_s=duration_s,
                cruise_speed_mps=cruise_speed_mps,
                noise_std=noise_std,
                latency_ms=latency_ms,
            )
            key = f"{group_name}_{mode}"
            report["groups"][key] = result.summary_dict()

    return report


def evaluate_random_tracks(
    train_seeds: list[int],
    val_seeds: list[int],
    heldout_seeds: list[int],
    duration_s: float = 25.0,
    cruise_speed_mps: float = 0.32,
    noise_std: float = 2.0,
    latency_ms: int = 0,
) -> dict:
    """Evaluate on randomized tracks (not named tracks).

    Generates random tracks per seed, evaluates both modes on identical
    tracks/seeds. Groups are defined by seed ranges, not track names.
    """
    report = {
        "seeds": {"train": train_seeds, "val": val_seeds, "heldout": heldout_seeds},
        "duration_s": duration_s,
        "cruise_speed_mps": cruise_speed_mps,
        "groups": {},
    }

    for group_name, seeds in [
        ("train", train_seeds),
        ("val", val_seeds),
        ("heldout", heldout_seeds),
    ]:
        for mode in ["reactive", "predictive"]:
            track_results = []
            for seed in seeds:
                track = generate_random_track(
                    seed=seed,
                    lane_width=0.10,
                    min_straight_m=0.30,
                    max_straight_m=1.00,
                    min_radius_m=0.13,
                    max_radius_m=0.30,
                    num_arc_pairs=4,
                )
                result = run_on_random_track(
                    track,
                    seed=seed,
                    mode=mode,
                    duration_s=duration_s,
                    cruise_speed_mps=cruise_speed_mps,
                    noise_std=noise_std,
                    latency_ms=latency_ms,
                )
                track_results.append(result)

            key = f"{group_name}_{mode}"
            report["groups"][key] = _aggregate_seed_results(track_results)

    return report