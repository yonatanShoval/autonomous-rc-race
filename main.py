"""Runs lane detection and the controller on a recorded video.

  python main.py videos/6.mp4            saves output/6_overlay.mp4 and output/6.csv
  python main.py videos/6.mp4 --show     also shows it while working (Q = quit)
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from controller import Controller
from lane_detector import LaneDetector
from output import Recorder, draw_overlay
from video_source import VideoFile

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    config = json.loads((HERE / "config.json").read_text())
    size = (config["frame_width"], config["frame_height"])
    source = VideoFile(args.video, *size)
    detector, controller = LaneDetector(config), Controller(config)
    recorder = Recorder(HERE / "output", Path(args.video).stem, source.fps, size)

    states, sure, busy = Counter(), 0, 0.0
    try:
        for number, time, image in source:
            start = perf_counter()
            lane = detector.detect(image)
            command = controller.update(lane, time)
            busy += perf_counter() - start
            states[command.state] += 1
            sure += lane.confidence >= config["detector"]["min_confidence"]
            frame = draw_overlay(image, lane, command, detector.view)
            recorder.add(time, number, command, frame)
            if args.show:
                cv2.imshow("Lane", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        recorder.close()
    count = max(sum(states.values()), 1)
    print(f"{args.video}: {count} of {source.frame_count} frames, confident {sure / count:.1%}, "
          f"{count / max(busy, 1e-9):.0f} FPS (detection + controller)")
    print("   ", ", ".join(f"{state} {n}" for state, n in states.items()))
    print("   ", recorder.video_path, "|", recorder.csv_path)


if __name__ == "__main__":
    main()
