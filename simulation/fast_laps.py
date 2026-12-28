"""Laps without pictures, about 20 times faster than real time, for comparing driving settings.

  python simulation/fast_laps.py --set target_straight_cm_s=20 target_bend_cm_s=12
  python simulation/fast_laps.py --cars friday_car second_car --laps 4 --show

The controller gets the true center line of the visible part of the road (with small errors)
instead of the detector, and the true movement (with small errors) instead of motion.py.
So this tests the driving only. Check the final settings also with --pictures.
"""
import argparse
import os
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from auto_drive import make_config
from controller import Controller
from lane_detector import CAR_X, CAR_Y, Lane, LaneDetector
from motion import add
from race import choose_method
from simulator import Simulator, load_config


# Middle of the longest straight part, cm after the start line
STRAIGHT = {"board1": -14, "board2": -30, "board3": 0, "board_real": 48, "board": 66, "printed": 9}


# Extra trouble, as measured on the real car (environment variables, for experiments):
# BLIND: share of the time without a measured speed. SLIP: wrong speeds per second.
# RW: the road width in cm that the program believes.
BLIND = float(os.environ.get('BLIND', 0))      # share of the time when the speed is not known, while fast


SLIP = float(os.environ.get('SLIP', 0))        # wrong speeds per second


class NoCamera:
    def __init__(self, *_): pass
    def render(self, *pose): return pose


class TrueMotion:
    """Same interface as motion.Odometer."""
    def __init__(self, turn_scale=1.05, way_scale=0.98):
        self.turn_scale, self.way_scale = turn_scale, way_scale
        self.rng, self.bad = np.random.default_rng(1), False
        self.place, self.way, self.last_step, self.measured, self.pose = np.zeros(3), 0.0, np.zeros(3), True, None

    def move(self, pose):
        x, y, h = pose
        if self.pose is not None:
            px, py, ph = self.pose
            dx, dy = x - px, y - py
            ahead, right = dx * math.cos(ph) + dy * math.sin(ph), -dx * math.sin(ph) + dy * math.cos(ph)
            wrong = 1.0
            if SLIP:                    # for a moment the video measures much too little or too much way
                self.left = getattr(self, "left", 0) - 1
                if self.left < -8 and self.rng.random() < SLIP / 25: self.left, self.wrong = 12, self.rng.choice([0.35, 0.5, 1.4])
                wrong = self.wrong if self.left > 0 else 1.0
            self.last_step = np.array([right, ahead * self.way_scale * wrong, (h - ph) * self.turn_scale])
            self.place = add(self.place, self.last_step)
            self.way += self.last_step[1]
        self.pose = pose
        fast = self.last_step[1] * 25 > 12
        if self.rng.random() < 0.05: self.bad = fast and self.rng.random() < BLIND
        self.measured = not (self.bad and self.rng.random() < 0.8)

    def update(self, *_): return self.place


def seen_lane(track, pose, config, rng, state):
    """The center line as the detector returns it, for a camera at this place."""
    x, y, h = pose
    s, offset = track.locate(x, y, near_s=state.get("s"))
    state["s"] = s
    state["noise"] = 0.95 * state.get("noise", 0.0) + 0.08 * rng.normal()
    way = (s + np.arange(0, 32, 1.0)) % track.length
    p = np.stack([np.interp(way, track.s, track.center[:, k]) for k in (0, 1)], 1) - (x, y)
    ahead, right = p @ (math.cos(h), math.sin(h)), p @ (-math.sin(h), math.cos(h))
    seen = (ahead > 6.5) & (ahead < 26) & (np.abs(right) < 0.9 * ahead + 1) & (np.abs(right) < 16)
    if not seen.any():
        return Lane(0.1, calibrated=True)
    first = int(seen.argmax())
    end = first + int(np.argmin(np.r_[seen[first:], False]))
    lane = Lane(0.9 if end - first >= 6 else 0.3, "dashes", calibrated=True)
    if end - first >= 2:
        ahead, right = ahead[first:end], right[first:end] + state["noise"] + 0.05 * rng.normal(size=end - first)
        # closer than the camera sees the detector continues straight
        back = np.arange(math.ceil(ahead[0] / 1.0), 0, -1.0)
        d = np.array([ahead[1] - ahead[0], right[1] - right[0]])
        d /= max(np.hypot(*d), 1e-6)
        lane.known_from = len(back)
        ahead, right = np.r_[ahead[0] - back * d[0], ahead], np.r_[right[0] - back * d[1], right]
        cm = config["real_width"] / 100
        lane.center = np.stack([CAR_X + right / cm, CAR_Y - (ahead - 2.5) / cm], 1)
    lane.debug = {"visible": None, "top": None}
    return lane


def one(job):
    track, car, reverse, laps, start, changes, pictures, show, seed, method = job
    import cv2
    import simulator
    cv2.setNumThreads(1)
    if not pictures:
        simulator.Camera = NoCamera
    sim_config = load_config(profile=car)
    if start is None:
        start = STRAIGHT[track]
        if reverse:
            length = np.hypot(*np.diff(np.load(HERE / "tracks" / f"{track}.npy"), axis=0).T).sum()
            start = length - start
    sim_config["rules"]["start_behind_line_cm"] = -start
    sim_config["tracks"][track]["reverse_direction"] ^= reverse
    config = make_config(sim_config, track)
    config["real_width"] = config["track"]["road_width_cm"]
    if os.environ.get("RW"): config["track"]["road_width_cm"] = float(os.environ["RW"])
    for change in [c for c in changes if c.startswith("real_")]:        # real_right=20: the car, not the settings
        side, value = change[5:].split("=")
        sim_config["car"][side if side in ("battery", "stick_percent", "turn_drag_percent", "speed_response_s", "curve", "steering_response_s") else f"turning_diameter_{side}_cm"] = float(value)
    changes = [c for c in changes if not c.startswith("real_")]
    choose_method(config, method, changes=changes)
    sim = Simulator(track, sim_config)
    begin = sim.referee.progress
    controller, rng, state, detector = Controller(config), np.random.default_rng(seed), {"s": start}, LaneDetector(config)
    controller.max_speed = 28 if method == "memory" else 15
    if not pictures:
        controller.odometer = TrueMotion(way_scale=0.98 * config["track"]["road_width_cm"] / config["real_width"])
    seen, rows, laps_out, back = sim.reset(), [], [], 0.0
    lap_begin, outs_before, reverses_before, worst, out_at = None, 0, 0, 0.0, []
    was = False
    W, V, F = [], [], []
    for number in range(int(laps * 60 / sim.dt)):
        time = number * sim.dt
        if pictures:
            lane = detector.detect(seen)
        else:
            controller.odometer.move(seen)
            lane = seen_lane(sim.track, seen, config, rng, state)
        command = controller.update(lane, time)
        if time < 1.0:
            command.speed = 0.0                     # it stands, like before Enter
        controller.sent(time, command.wheel, command.speed)
        if show and number % 5 == 0:
            print(f"{time:5.1f} s {sim.referee.s:4.0f} off {sim.referee.offset:+.1f} (seen {controller.offset:+.1f}) v {sim.car.speed:4.1f} "
                  f"goal {controller.speeds.target:4.1f} {command.state[:5]} wheel {command.wheel:3.0f} power {command.speed:3.0f} "
                  f"place {controller.laps.place and round(controller.laps.place)} ratio {controller.speeds.ratio[0]:.2f} {controller.speeds.ratio[1]:.2f}")
        W.append(command.wheel); F.append(sim.referee.offset); V.append(sim.car.speed)
        seen = sim.step(command.wheel, command.speed)
        if lap_begin is None and sim.car.speed > 0.5:
            lap_begin = time
        out = sim.referee.out["one_wheel"]
        if out and not was:
            out_at.append(round(sim.referee.s))
        was, worst = out, max(worst, abs(sim.referee.offset))
        if sim.referee.progress - begin >= sim.track.length * (len(laps_out) + 1):
            outs, reverses = sim.referee.exits["one_wheel"], controller.recovery.count
            laps_out.append(f"{time - lap_begin:5.1f}s out {outs - outs_before} back {reverses - reverses_before} max {worst:3.1f}")
            lap_begin, outs_before, reverses_before, worst = time, outs, reverses, 0.0
            if len(laps_out) == laps:
                break
        if sim.referee.offset_max > 14:
            break
    learned = f"circle {controller.circle.diameter[True]:.0f}/{controller.circle.diameter[False]:.0f}, " if hasattr(controller, "circle") else ""
    memory = controller.laps
    end = "" if len(laps_out) == laps else f"  STOPPED after {(sim.referee.progress - begin) / sim.track.length:.2f} laps"
    return (f"{track} {car}{' reverse' if reverse else ''} {' '.join(changes)}\n   " + " | ".join(laps_out)
            + f"{end} full {np.mean(np.abs(np.array(W[60:])-50)>45):.2f} wmove {np.mean(np.abs(np.diff(W[60:])))*25:.0f} side {np.min(F[60:]):.1f}..{np.max(F[60:]):.1f} vmax {np.percentile(V,95):.0f} ({learned}length {memory.length and round(memory.length)}, program counted {len(memory.laps)}, out at {out_at[:14]})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--tracks", nargs="+", default=["board1"])
    parser.add_argument("--cars", nargs="+", default=["friday_car"])
    parser.add_argument("--laps", type=int, default=4)
    parser.add_argument("--start", type=float, help="cm after the start line. Without it: the middle of a long\nstraight part, for board1 50 cm before the first corner")
    parser.add_argument("--both", action="store_true", help="both directions")
    parser.add_argument("--method", default="memory", help="as in race.py")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    parser.add_argument("--try", nargs="*", default=[""], dest="tries", metavar="A=1,B=2", help="one run for each of these, on top of --set")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--pictures", action="store_true", help="real pictures and the real detector (slow)")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    jobs = [(t, c, r, args.laps, args.start, [*args.set, *[x for x in more.split(",") if x]], args.pictures, args.show, seed, args.method)
            for t in args.tracks for r in ((False, True) if args.both else (args.reverse,)) for c in args.cars for more in args.tries for seed in range(args.seeds)]
    if args.show or len(jobs) == 1:
        for job in jobs:
            print(one(job), flush=True)
        return
    with Pool(4) as pool:
        for text in pool.imap(one, jobs):
            print(text, flush=True)


if __name__ == "__main__":
    main()
