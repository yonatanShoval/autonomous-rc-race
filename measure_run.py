"""Measures the real car from a recording of race.py and its CSV.

  python measure_run.py output/race_20261225_113206          prints the values, changes nothing

How the car moves is measured from the ground in its own video: follow small spots in the
bird's-eye view for about 0.4 s, and find the shift and the turn that explain them.
Then compare with the Wheel % and Speed % that were sent:
  delay             the time shift for which the wheel explains the turning best
  steering offset   the Wheel % at which the car really drives straight
  turning circle    from the slope of curvature against Wheel %, for each side
  speed             cm/s for each Speed %, with an almost straight wheel
  slow in turns     the same at a sharp wheel
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from lane_detector import CAR_X, CAR_Y, ROAD, LaneDetector

HERE = Path(__file__).parent
BETWEEN = 10            # frames between the two compared pictures
MIN_POINTS = 8          # spots that must agree about the movement


def read_motion(recording, config):
    """Rows of (time, cm/s ahead, turning in radians/s, right is positive), and the sent commands."""
    with open(f"{recording}.csv") as file:
        rows = [[float(r[k]) for k in ("time", "wheel", "speed")] for r in csv.DictReader(file)]
    sent = np.array(rows)
    detector = LaneDetector(config)
    video = cv2.VideoCapture(f"{recording}_original.avi")
    cm = config["track"]["road_width_cm"] / ROAD
    axle = np.array([CAR_X, CAR_Y + config["controller"]["camera_to_rear_axle_cm"] / cm])
    before, found = [], []
    for time, *_ in sent:
        ok, image = video.read()
        if not ok:
            break
        image = cv2.resize(image, (config["frame_width"], config["frame_height"]), interpolation=cv2.INTER_AREA)
        lane = detector.detect(image)
        if not lane.calibrated or lane.confidence < 0.5:
            before.clear()
            continue
        top, visible = detector.view.warp(image, lane.horizon)
        before.append((time, cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), visible))
        if len(before) <= BETWEEN:
            continue
        old_time, old, old_visible = before.pop(0)
        if not 0.2 < time - old_time < 1:
            continue
        mask = old_visible.astype(np.uint8) * 255
        mask[:70] = 0
        spots = cv2.goodFeaturesToTrack(old, 120, 0.02, 5, mask=mask)
        if spots is None or len(spots) < MIN_POINTS:
            continue
        # Follow them through every picture: a small step cannot jump to a similar spot
        moved, ok = spots, np.ones(len(spots), bool)
        for _, picture, _ in before:
            moved, found_it, _ = cv2.calcOpticalFlowPyrLK(old, picture, moved, None, winSize=(21, 21), maxLevel=3)
            ok &= found_it[:, 0] > 0
            old = picture
        if ok.sum() < MIN_POINTS:
            continue
        # Measured around the rear axle, so sideways slip does not look like turning
        matrix, same = cv2.estimateAffinePartial2D(spots[ok] - axle, moved[ok] - axle, ransacReprojThreshold=2.5)
        if matrix is None or same.sum() < MIN_POINTS or abs(np.hypot(*matrix[0, :2]) - 1) > 0.06:
            continue
        seconds = time - old_time
        turn = -np.arctan2(matrix[1, 0], matrix[0, 0])
        found.append((time - seconds / 2, np.hypot(*matrix[:, 2]) * np.sign(matrix[1, 2]) * cm / seconds, turn / seconds))
    return np.array(found), sent


def sent_before(times, sent, delay, column, window=0.4):
    """Average command in the window of the measurement, `delay` seconds earlier."""
    total = np.r_[0, np.cumsum(np.diff(sent[:, 0]) * sent[:-1, column])]
    at = lambda t: np.interp(t, sent[:, 0], total)
    return (at(times - delay + window / 2) - at(times - delay - window / 2)) / window


def fit(motion, sent, delay):
    """(mean error, right slope, left slope, curvature at Wheel 50) for this delay."""
    time, speed, turn = motion.T
    curvature = turn / np.maximum(speed, 0.1)
    wheel = sent_before(time, sent, delay, 1) - 50
    use = (speed > 3) & (np.abs(curvature) < 0.2)
    table = np.stack([np.maximum(wheel, 0), np.minimum(wheel, 0), np.ones(len(wheel))], 1)[use]
    answer, *_ = np.linalg.lstsq(table, curvature[use], rcond=None)
    return np.abs(table @ answer - curvature[use]).mean(), *answer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("recording", help="without _original.avi")
    parser.add_argument("--config", default=HERE / "config.json", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    motion, sent = read_motion(args.recording, config)
    if len(motion) < 200:
        raise SystemExit(f"Only {len(motion)} measurements, not enough. Was the car driving?")

    delays = np.arange(0.1, 0.9, 0.05)
    delay = min(delays, key=lambda d: fit(motion, sent, d)[0])
    _, right, left, at_50 = fit(motion, sent, delay)
    straight = 50 - at_50 / (left if at_50 > 0 else right)
    print(f"{len(motion)} measurements")
    print(f"delay                  {delay:.2f} s")
    print(f"drives straight at     Wheel {straight:.1f}%   (50 = no steering offset)")
    print(f"turning circle right   {2 / (50 * right + at_50):.1f} cm")
    print(f"turning circle left    {2 / (50 * left - at_50):.1f} cm")
    time, speed, _ = motion.T
    wheel, percent = sent_before(time, sent, delay, 1), sent_before(time, sent, delay, 2)
    print("\nSpeed %   cm/s almost straight   cm/s wheel above 90 or below 10")
    for low in range(3, 100, 5):
        row = []
        for sharp in (np.abs(wheel - 50) < 20, np.abs(wheel - 50) > 40):
            use = sharp & (percent >= low) & (percent < low + 5)
            row.append(f"{np.median(speed[use]):.1f} ({use.sum()})" if use.sum() >= 15 else "-")
        if row != ["-", "-"]:
            print(f"{low + 2:>5}     {row[0]:<22} {row[1]}")


if __name__ == "__main__":
    main()
