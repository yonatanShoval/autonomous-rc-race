"""Measures the lane detection against hand-made labels (labels.json).

The labels are the middles of the center dashes, marked by a person looking at
the frames, without using the detector. The error is the distance from each
labeled dash to the detected center line, in percent of the road width.

  python evaluate.py            all frames of all labeled videos
  python evaluate.py --quick    only the frames shortly before each label
  python evaluate.py --videos 5 6    only these videos
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from lane_detector import CAR_X, CAR_Y, ROAD, LaneDetector

HERE = Path(__file__).parent
WRONG = 20.0        # a mean error above this (% of road width) is a wrong line
JUMP = 25.0         # line moved this much (% of road width) between two frames
FAR = 1.8           # ignore labels farther than this many road widths


def to_ground(view, points, horizon):
    """Camera image points -> bird's-eye points (opposite of view.to_image)."""
    p = (np.asarray(points, float) - [(view.w - 1) / 2, (view.h - 1) / 2]) / view.f
    p *= 1 + view.k1 * (p ** 2).sum(1, keepdims=True)
    seen = (horizon - (view.h - 1) / 2) / view.f
    tilt = np.arctan(seen * (1 + view.k1 * seen ** 2))
    down = np.maximum(p[:, 1] * np.cos(tilt) - np.sin(tilt), 1e-3)
    ahead = (np.cos(tilt) + p[:, 1] * np.sin(tilt)) / down
    return np.stack([CAR_X + p[:, 0] / down * view.scale, CAR_Y - ahead * view.scale], 1)


def distance_to_line(points, line):
    a, b = line[:-1], line[1:]
    d = b - a
    t = ((points[:, None] - a) * d).sum(2) / np.maximum((d ** 2).sum(1), 1e-6)
    near = a + np.clip(t, 0, 1)[..., None] * d
    return np.hypot(*(points[:, None] - near).transpose(2, 0, 1)).min(1)


def run(job):
    name, labels, quick, config = job
    cv2.setNumThreads(1)
    detector = LaneDetector(config)
    size = (config["frame_width"], config["frame_height"])
    video = cv2.VideoCapture(str(HERE / "videos" / f"{name}.mp4"))
    wanted = {label["frame"]: label for label in labels}
    needed = set(range(30)).union(*(range(f - 20, f + 1) for f in wanted)) if quick else None
    rows, sure, times, number = [], [], [], -1
    jumps, last, last_number = [], None, -9
    while video.grab():
        number += 1
        if quick and (number not in needed or number > max(wanted)):
            continue
        image = video.retrieve()[1]
        if (image.shape[1], image.shape[0]) != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        start = perf_counter()
        lane = detector.detect(image)
        times.append(perf_counter() - start)
        confident = lane.confidence >= config["detector"]["min_confidence"]
        sure.append(confident)
        # sudden jump: the near part of the line, compared with the frame before
        if confident and last is not None and last_number == number - 1:
            near = lane.center[np.hypot(lane.center[:, 0] - CAR_X, lane.center[:, 1] - CAR_Y) < 1.2 * ROAD]
            moved = np.median(distance_to_line(near, last)) / ROAD * 100 if len(near) else 0
            if moved > JUMP:
                jumps.append(number)
        last, last_number = (lane.center, number) if confident and detector.calibrated else (None, -9)
        if number in wanted:
            label, error = wanted[number], None
            if label["center"]:
                points = to_ground(detector.view, label["center"], lane.horizon)
                far = np.hypot(points[:, 0] - CAR_X, points[:, 1] - CAR_Y) > FAR * ROAD
                far[0] = False
                error = distance_to_line(points[~far], lane.center) / ROAD * 100 \
                    if lane.center is not None else np.array([100.0])
            rows.append((name, number, label["group"], confident, lane.confidence, lane.source,
                         None if error is None else float(error.mean()),
                         None if error is None else float(error[0])))
    return name, rows, float(np.mean(sure)), float(np.median(times) * 1000), jumps, \
        [i for i, ok in enumerate(sure) if not ok]


def report(title, rows):
    scored = [r for r in rows if r[6] is not None]
    ok = [r for r in scored if r[3]]
    errors = np.array([r[6] for r in ok])
    wrong = [r for r in ok if r[6] > WRONG]
    print(f"{title:22s} labels {len(scored):3d} | confident {len(ok):3d} | error median "
          f"{np.median(errors):5.1f}%  mean {errors.mean():5.1f}% | nearest dash "
          f"{np.median([r[7] for r in ok]):5.1f}% | within 10%: {np.mean(errors <= 10):4.0%} | "
          f"confident but wrong {len(wrong)}/{len(scored)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--list", action="store_true", help="show every labeled frame")
    parser.add_argument("--videos", nargs="*", help="names without .mp4")
    args = parser.parse_args()
    config = json.loads((HERE / "config.json").read_text())
    labels = json.loads((HERE / "labels.json").read_text())
    jobs = [(name, items, args.quick, config) for name, items in labels.items()
            if not args.videos or name in args.videos]
    jobs.sort(key=lambda j: -len(j[1]))
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(run, jobs))
    tracks = {"dark": [], "board": []}
    for name, rows, sure, ms, jumps, unsure in results:
        tracks["board" if len(name) == 1 else "dark"] += rows
        print(f"{name}: confident frames {sure:.1%}{' (partial)' if args.quick else ''}, {ms:.0f} ms/frame")
        if not args.quick:
            print(f"    sudden jumps: {len(jumps)} {jumps}")
            runs = np.split(np.array(unsure), np.flatnonzero(np.diff(unsure) > 1) + 1) if unsure else []
            print("    unsure for 5 frames or more:", [f"{q[0]}-{q[-1]}" for q in runs if len(q) >= 5])
    for track, rows in tracks.items():
        for group in ("tuning", "random"):
            part = [r for r in rows if r[2] == group]
            if any(r[3] and r[6] is not None for r in part):
                report(f"{track} / {group}", part)
        for r in rows:
            if args.list or r[6] is None or (r[3] and r[6] > WRONG):
                note = "no dashes to compare" if r[6] is None else f"error {r[6]:.0f}%, nearest {r[7]:.0f}%"
                print(f"    {r[0]} #{r[1]} ({r[2]}) confidence {r[4]:.2f} {r[5]}: {note}")
