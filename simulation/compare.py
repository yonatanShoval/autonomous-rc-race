"""Compares versions of the controller on the simulator, with full pictures.

  python simulation/compare.py                                 board1, both directions, both cars
  python simulation/compare.py --speeds 7 --repeats 2 --tracks board_real

Each run is one lap. In repeat 1 the car is exactly as in its profile. In the others the
delay (15%), the speed (15%) and the steering center (2%) are changed at random, the same
for every version. The controller does not know about these changes.
"""
import argparse
import contextlib
import io
from multiprocessing import Pool

import cv2
import numpy as np

from auto_drive import drive
from simulator import load_config

OFF = ["use_delay_compensation=0", "use_path_planning=0", "use_inner_side=0", "use_offset_learning=0"]
VERSIONS = {
    "before": OFF + ["look_ahead_cm=14", "turning_margin=1"],
    "simple": ["use_path_planning=0"],
    "planner": ["use_path_planning=1"],
}


def speed_percent(cm_s, profile):
    car = load_config(profile=profile)["car"]
    points = car.get("speed_points", [[0, 0], [100, car["max_speed_cm_s"]]])
    return float(np.interp(cm_s, [p[1] for p in points], [p[0] for p in points]))


def one_run(job):
    version, track, reverse, profile, cm_s, repeat = job
    cv2.setNumThreads(1)
    change = np.random.default_rng(repeat).uniform(-1, 1, 3) if repeat > 1 else np.zeros(3)

    def disturb(cfg):
        for name in cfg["delay"]:
            cfg["delay"][name] *= 1 + 0.15 * change[0]
        points = cfg["car"].get("speed_points", [[0, 0], [100, cfg["car"]["max_speed_cm_s"]]])
        cfg["car"]["speed_points"] = [[p, v * (1 + 0.15 * change[1])] for p, v in points]
        cfg["car"]["steering_off_center"] += 2 * change[2]
    percent = speed_percent(cm_s, profile)
    settings = VERSIONS[version] + [f"speed_min={percent}", f"speed_max={percent}"]
    with contextlib.redirect_stdout(io.StringIO()):
        sim, exits, sure, lost = drive(track, 1.4 * 400 / cm_s, settings, profile, save=False, laps=1,
                                       stop_when_out=True, disturb=disturb, reverse=reverse)
    laps = sim.referee.laps
    return job, bool(laps), bool(laps and laps[0][1]), sim.referee.offset_max, len(exits), lost


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--tracks", nargs="*", default=["board1"])
    parser.add_argument("--cars", nargs="*", default=["real_car", "real_car_worse"])
    parser.add_argument("--speeds", nargs="*", type=float, default=[7, 10, 14, 18], help="cm/s")
    parser.add_argument("--versions", nargs="*", default=list(VERSIONS), choices=list(VERSIONS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--one-way", action="store_true", help="only the normal direction")
    args = parser.parse_args()
    groups = [(track, reverse, car, speed) for track in args.tracks
              for reverse in ((False,) if args.one_way else (False, True))
              for car in args.cars for speed in args.speeds]
    jobs = [(version, *group, repeat) for group in groups for version in args.versions
            for repeat in range(1, args.repeats + 1)]
    print("track, direction, car, cm/s, version: finished laps, clean laps, max cm from center, "
          "wheel exits per run, detection lost per run", flush=True)
    found = {}
    with Pool(3) as pool:
        for result in pool.imap(one_run, jobs):
            job = result[0]
            rows = found.setdefault(job[:-1], [])
            rows.append(result[1:])
            if len(rows) == args.repeats:
                r = np.array(rows, float)
                print(f"{job[1]:10s} {'reverse' if job[2] else 'forward'} {job[3]:14s} {job[4]:4g} {job[0]:8s} "
                      f"{r[:, 0].sum():.0f}/{len(r)}  {r[:, 1].sum():.0f}/{len(r)}  {r[:, 2].max():4.1f}  "
                      f"{r[:, 3].mean():.1f}  {r[:, 4].mean():.1f}", flush=True)


if __name__ == "__main__":
    main()
