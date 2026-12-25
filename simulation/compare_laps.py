"""Several laps in one run: time and errors of every lap, for different settings.

  python simulation/compare_laps.py --versions base memory --tracks board1 --laps 4
  python simulation/compare_laps.py --versions base forward --speeds 7 12 18 --laps 1

The numbers of each lap are the true ones, from the simulator:
  time (s) / times a wheel was outside the road / largest distance from the center (cm)
"""
import argparse
import contextlib
import io
from multiprocessing import Pool

import cv2
import numpy as np

from auto_drive import drive
from compare import speed_percent

ON = {"power": "use_turn_power=1", "speed": "use_live_speed=1", "forward": "use_feed_forward=1",
      "memory": "use_lap_memory=1", "recovery": "use_recovery=1", "reverse": "use_planned_reverse=1"}
OLD = ["look_ahead_cm=14", "turning_margin=1", "use_delay_compensation=0"]
VERSIONS = {
    "base": [], "power": [ON["power"]], "speed": [ON["speed"]],
    "speed+power": [ON["speed"], ON["power"]],
    "forward": [ON["speed"], ON["forward"]], "all-memory": [ON[n] for n in ("power", "speed", "forward")],
    # the same as race.py --method memory
    "memory": [ON[n] for n in ("speed", "memory", "recovery")],
    "memory+power": [ON[n] for n in ("speed", "memory", "recovery", "power")],
    "memory+fwd": [ON[n] for n in ("speed", "memory", "recovery", "power", "forward")],
    "reverse": [ON[n] for n in ("speed", "forward", "reverse")],
    "speed+rec": [ON["speed"], ON["recovery"]],
    "all": list(ON.values()),
    "old": OLD, "old+memory": OLD + [ON[n] for n in ("speed", "memory", "recovery")],
}


def one_run(job):
    version, track, reverse, profile, cm_s, laps, more = job
    cv2.setNumThreads(1)
    settings = VERSIONS[version] + more
    if cm_s:
        percent = speed_percent(cm_s, profile)
        settings = settings + [f"speed_min={percent}", f"speed_max={percent}"]
    with contextlib.redirect_stdout(io.StringIO()):
        sim, exits, sure, lost = drive(track, laps * 75, settings, profile, save=False, laps=laps, reverse=reverse)
    trace = np.array(sim.referee.trace)
    ends = np.flatnonzero(np.diff(trace[:, 0]) < -sim.track.length / 2) + 1
    parts = [p for p in np.split(np.abs(trace[:, 1]), ends) if len(p) > 1000]
    lap_of = lambda t: sum(np.cumsum([x for x, _ in sim.referee.laps]) < t)
    outs = np.bincount([lap_of(e["time"]) for e in exits], minlength=laps)
    rows = [f"{t:5.1f}/{outs[i]}/{parts[i].max():3.1f}" for i, (t, _) in enumerate(sim.referee.laps) if i < len(parts)]
    memory = sim.controller.laps
    note = f"lap length {memory.length and round(memory.length)}/{sim.track.length:.0f}, recoveries {sim.controller.recovery.count}"
    if len(rows) < laps:
        note += f", STOPPED after {sim.referee.progress / sim.track.length:.2f} laps"
    return f"{version:12s} {track:10s} {'reverse' if reverse else 'forward'} {profile:14s} {cm_s or '-':>4} | " \
           + "  ".join(rows) + f" | {note}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--versions", nargs="+", default=["base", "all"], choices=list(VERSIONS))
    parser.add_argument("--tracks", nargs="+", default=["board1"])
    parser.add_argument("--cars", nargs="+", default=["real_car", "real_car_worse"])
    parser.add_argument("--speeds", nargs="+", type=float, default=[0], help="cm/s, 0 = the speeds of config.json")
    parser.add_argument("--laps", type=int, default=4)
    parser.add_argument("--one-way", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    args = parser.parse_args()
    jobs = [(v, t, r, c, s, args.laps, args.set) for t in args.tracks for r in ((False,) if args.one_way else (False, True))
            for c in args.cars for s in args.speeds for v in args.versions]
    with Pool(4) as pool:
        for line in pool.imap(one_run, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
