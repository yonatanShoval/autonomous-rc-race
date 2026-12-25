"""Drives only through the sharp corners, with and without the planned drive backward.

  python simulation/corners.py                              board1, both directions
  python simulation/corners.py --cars second_car --show     prints every quarter of a second

The settings are those of race.py --method memory.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from auto_drive import make_config
from controller import Controller
from lane_detector import LaneDetector
from race import choose_method
from simulator import Simulator, load_config

CORNERS = {("board1", False): (30, 85, 143), ("board1", True): (36, 87, 146, 207)}     # cm after the start line
BEFORE, AFTER = 28, 32                  # cm to drive before and after the corner


def one(job):
    track, reverse, corner, car, planned, show, changes = job
    cv2.setNumThreads(1)
    sim_config = load_config(profile=car)
    sim_config["rules"]["start_behind_line_cm"] = -(corner - BEFORE)
    sim_config["tracks"][track]["reverse_direction"] ^= reverse
    config = make_config(sim_config, track)
    choose_method(config, "memory", changes=[f"use_planned_reverse={int(planned)}", *changes])
    sim = Simulator(track, sim_config)
    detector, controller = LaneDetector(config), Controller(config)
    controller.max_speed = 25
    frame, begin, lines, way_back, out_time = sim.reset(), sim.referee.progress, [], 0.0, 0.0
    for number in range(40 * 25):
        time = number * sim.dt
        command = controller.update(detector.detect(frame), time)
        controller.sent(time, command.wheel, command.speed)
        if show and number % 6 == 0:
            lines.append(f"   {time:5.1f} {command.state[:6]} wheel {command.wheel:3.0f} speed {command.speed:4.0f} "
                         f"real {sim.car.speed:5.1f} offset {sim.referee.offset:+.1f} (seen {controller.offset:+.1f}) "
                         f"at {sim.referee.s:.0f} plan {controller.recovery.planned} need {controller.need_reverse}")
        frame = sim.step(command.wheel, command.speed)
        way_back += max(-sim.car.speed, 0) * sim.dt
        out_time += sim.referee.out["one_wheel"] * sim.dt
        if sim.referee.progress - begin > BEFORE + AFTER:
            break
    done = sim.referee.progress - begin > BEFORE + AFTER
    text = (f"{track} {'reverse' if reverse else 'forward'} {corner:3d} cm {car:14s} "
            f"{'with   ' if planned else 'without'} | {'passed' if done else 'STUCK '} {time:5.1f} s | "
            f"wheel out {sim.referee.exits['one_wheel']} times {out_time:4.1f} s | "
            f"max {sim.referee.offset_max:3.1f} cm | back {controller.recovery.count} times {way_back:4.1f} cm")
    return "\n".join([text, *lines]), planned, sim.referee.exits["one_wheel"], out_time, time, done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--cars", nargs="+", default=["real_car", "real_car_worse", "second_car"])
    parser.add_argument("--corners", nargs="*", type=int, help="only these")
    parser.add_argument("--only", choices=["with", "without"])
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    jobs = [(track, reverse, corner, car, planned, args.show, args.set)
            for (track, reverse), corners in CORNERS.items() for corner in corners
            if not args.corners or corner in args.corners
            for car in args.cars for planned in (False, True)
            if not args.only or planned == (args.only == "with")]
    results = []
    with Pool(4) as pool:
        for result in pool.imap(one, jobs):
            print(result[0], flush=True)
            results.append(result[1:])
    for planned in (False, True):
        rows = np.array([r[1:] for r in results if r[0] == planned], float)
        if len(rows):
            print(f"{'WITH' if planned else 'WITHOUT'}: wheel out {rows[:, 0].sum():.0f} times, {rows[:, 1].sum():.1f} s; "
                  f"driving {rows[:, 2].sum():.0f} s; passed {rows[:, 3].sum():.0f} of {len(rows)}")


if __name__ == "__main__":
    main()
