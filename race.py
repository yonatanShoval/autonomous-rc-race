"""Drives the real car: live video -> lane detector -> controller -> car.

  python race.py                    starts stopped, at the lowest speed
  python race.py --max-speed 20     allows a higher Speed %
  python race.py --fake             rehearsal without a car, plays videos/6.mp4

Keys (click the video window first):
  Enter = drive    Space = STOP (works from any window)    Esc = quit
  Up / Down = maximum speed 5% more / less, also while driving
  0 = calibrate again, only while stopped

Calibration does not work on the checkered start line. Put the car on a straight
part before the line. The program tries again by itself every 5 seconds.

Saved in output/: race_DATE_TIME_original.avi, ..._overlay.mp4 and .csv
In the CSV, Speed is 0 whenever the car was told to stop.
"""
import argparse
import json
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from car_link import (DOWN, ENTER, ESC, SPACE, UP, CarLink, check_config, load_car_config, open_stream,
                      space_pressed)
from controller import Controller
from lane_detector import LaneDetector
from live import (GRAY, GREEN, RED, LiveRecorder, RecordedVideo, Result, Window,
                  finish_when_window_closes, fit, write)
from output import draw_overlay

HERE = Path(__file__).parent
FIRST_MAX_SPEED = 5         # Speed %, very low on purpose
SPEED_STEP = 5              # Speed %, for one press of Up or Down
CALIBRATION_SECONDS = 5     # after this time without success: tell the user, and begin again
CANNOT_CALIBRATE = ("CANNOT CALIBRATE. Move the car to a straight part",
                    "BEFORE the start line, not on the checkered squares.")


def add_status(frame, status, details, keys="Enter = drive   SPACE = STOP   Up/Down = speed   Esc = quit   0 = calibrate again"):
    """Three rows at the bottom of the picture."""
    height = frame.shape[0]
    frame[height - 84:] //= 3
    write(frame, status, 10, height - 56, GREEN if status == "DRIVING" else RED, 0.8, 2)
    write(frame, details, 10, height - 32)
    write(frame, keys, 10, height - 10, GRAY, 0.45)
    return frame


def race(car_cfg, config, max_speed, folder, name, window,
         space=space_pressed, open_capture=open_stream):
    """Returns (number of processed frames, number of confident frames, recorder)."""
    highest = min(car_cfg["max_speed_percent"], config["controller"]["speed_max"])
    max_speed = min(max_speed, highest)
    car_cfg = {**car_cfg, "max_speed_percent": max_speed}      # CarLink also checks this limit
    check_config(car_cfg)
    size = (config["frame_width"], config["frame_height"])
    detector, controller = LaneDetector(config), Controller(config)
    calibrated = failed = False
    calibration_began = None            # video time of its first frame
    frames = sure = 0
    finished = deque(maxlen=30)         # times, for the FPS
    message, message_until = "", 0.0
    screen = np.zeros((size[1], size[0], 3), np.uint8)

    recorder = LiveRecorder(folder, name, size)
    finish_when_window_closes(recorder)
    try:
        video = RecordedVideo(car_cfg["video_url"], recorder.add_frame, open_capture)
        with CarLink(car_cfg, video, space=space) as car:
            while True:
                received = car.video.read(timeout=0.03)
                if received is not None:
                    number, time, image = received
                    image = fit(image, size)
                    lane = detector.detect(image)
                    calibrated = lane.calibrated
                    if calibrated:
                        failed = False
                    elif calibration_began is None:
                        calibration_began = time
                    elif time - calibration_began > CALIBRATION_SECONDS:
                        # Forget what was measured in the bad place
                        failed, calibration_began = True, None
                        detector, controller = LaneDetector(config), Controller(config)
                    command = controller.update(lane, time)
                    command.speed = min(command.speed, max_speed)
                    car.drive(command.wheel, command.speed)

                    frames += 1
                    sure += lane.confidence >= config["detector"]["min_confidence"]
                    finished.append(perf_counter())
                    fps = (len(finished) - 1) / max(finished[-1] - finished[0], 1e-6)
                    status = car.status
                    if status != "driving":
                        command = replace(command, speed=0.0)
                    controller.sent(time, command.wheel, command.speed)
                    details = (f"confidence {lane.confidence:.2f}   {fps:.0f} FPS (video {car.video.fps:.0f})   "
                               f"max speed {max_speed:g}%")

                    def draw(picture, now=(lane, command, detector.view, status.upper(), details)):
                        return add_status(draw_overlay(picture, *now[:3]), *now[3:])
                    screen = draw(image)
                    recorder.add_result(Result(number, command, screen, draw))
                    shown = screen
                elif car.video.age() > car_cfg["stop_after_s"]:
                    waiting = "NO VIDEO YET" if not frames else "VIDEO LOST"
                    shown = add_status(screen // 2, waiting, "Is this computer on the car's WiFi? "
                                       "Trying again. Help: python car_tools.py check")

                problem = recorder.error or car.network_error
                if perf_counter() < message_until:
                    problem = message
                if failed or problem:
                    shown = shown.copy()
                if failed:
                    for i, line in enumerate(CANNOT_CALIBRATE):
                        write(shown, line, 10, 160 + 34 * i, RED, 0.85, 2)
                if problem:
                    write(shown, problem, 10, 110, RED, 0.6, 2)
                key = window.show(shown)
                if key == ESC:
                    break
                elif key == SPACE:
                    car.stop("Space")
                elif key == ENTER:
                    if calibrated and car.video.age() < car_cfg["stop_after_s"]:
                        if car.status != "driving":
                            controller.new_run()
                        car.start()
                    else:
                        message = "NOT READY: wait for video and calibration, then press Enter again"
                        message_until = perf_counter() + 3
                elif key in (UP, DOWN):
                    change = SPEED_STEP if key == UP else -SPEED_STEP
                    max_speed = min(max(max_speed + change, SPEED_STEP), highest)
                    car_cfg["max_speed_percent"] = max_speed
                elif key == ord("0") and car.status != "driving":
                    car.stop("new calibration")
                    detector, controller = LaneDetector(config), Controller(config)
                    calibrated, failed, calibration_began = False, False, None
    finally:
        print("Saving the recording...")
        recorder.close()
        window.close()
    return frames, sure, recorder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--max-speed", type=float, default=FIRST_MAX_SPEED, metavar="PERCENT")
    parser.add_argument("--fake", nargs="?", const=str(HERE / "videos" / "6.mp4"), metavar="VIDEO")
    args = parser.parse_args()
    if not 0 < args.max_speed <= 100:
        parser.error("--max-speed must be above 0 and up to 100")

    car_cfg = load_car_config()
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    kind = "race"
    if args.fake:
        from fake_car import fake_config
        car_cfg, kind = fake_config(car_cfg, args.fake), "fake"
    name = f"{kind}_{datetime.now():%Y%m%d_%H%M%S}"
    print(__doc__)
    frames, sure, recorder = race(car_cfg, config, args.max_speed, HERE / "output", name, Window("Race"))
    print(f"Car stopped. {frames} frames processed, confident {sure / max(frames, 1):.0%}. "
          f"{recorder.saved} frames saved, {recorder.dropped} lost by the recorder.")
    if recorder.saved:
        print(f"Files: {HERE / 'output' / name}*")


if __name__ == "__main__":
    main()
