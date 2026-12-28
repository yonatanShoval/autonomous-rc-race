"""Drives the real car: live video -> lane detector -> controller -> car.

  python race.py                    starts stopped, at the lowest speed
  python race.py --max-speed 20     allows a higher Speed %
  python race.py --method old       the settings of the first car's runs, to compare
  python race.py --method memory    lap memory and recovery, on top of new (or --base old)
  python race.py --seconds 60       stops by itself 60 s after the car first moves
  python race.py --set use_turn_power=1    change settings of config.json for this run only
  python race.py --fake             rehearsal without a car, plays videos/6.mp4

Keys (click the video window first):
  Enter = drive    Space = STOP (works from any window)    Esc = quit
  Up / Down = maximum speed 5% more / less, also while driving
              with --method memory: both target speeds (cm/s) 10% more / less
  0 = calibrate again, only while stopped

Calibration does not work on the checkered start line. Put the car on a straight
part before the line. The program tries again by itself every 5 seconds.

Saved in output/: race_DATE_TIME_original.avi, ..._overlay.mp4, .csv and
_settings.json (the method and all the settings of this run)
In the CSV, Speed is 0 whenever the car was told to stop.
"""
import argparse
import json
import threading
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep
from types import SimpleNamespace

import numpy as np

from car_link import (DOWN, ENTER, ESC, SPACE, UP, CarLink, check_config, load_car_config, space_pressed,
                      stream_opener)
from controller import Controller
from lane_detector import LaneDetector
from live import (GRAY, GREEN, RED, LiveRecorder, RecordedVideo, Result, Window,
                  finish_when_window_closes, fit, write)
from output import draw_overlay

HERE = Path(__file__).parent
FIRST_MAX_SPEED = 5         # Speed %, very low on purpose
SPEED_STEP = 5              # Speed %, for one press of Up or Down
WINDOW_EVERY_S = 0.05       # the window needs fewer pictures than the steering
METHODS = {                 # what each method changes in config.json
    "new": {},
    "old": {"look_ahead_cm": 14.0, "turning_margin": 1.0, "use_delay_compensation": False,
            "use_offset_learning": True},
}
# On top of old or new.
MEMORY = {"use_live_speed": True, "use_speed_control": True, "use_lap_memory": True,
          "use_recovery": True, "use_planned_reverse": True}


def fit_to_road(config, detector):
    """The camera is always at the same height, so the road width can be measured from it. All the
    cm in the program come from this width. On a road like the long board nothing changes; on a
    clearly wider road the cm are corrected, and the settings of "wide_road" are used."""
    track, wide = config["track"], config["wide_road"]
    before = config.setdefault("_normal", {"width": track["road_width_cm"], "controller": dict(config["controller"])})
    track["road_width_cm"], config["controller"] = before["width"], dict(before["controller"])
    share = wide["normal_scale"] / detector.view.scale
    if share < wide["from_share"]:
        print(f"Road: normal width ({share:.2f}), the usual settings")
        return
    track["road_width_cm"] = round(before["width"] * min(share, wide["most_share"]), 2)
    config["controller"].update(wide["controller"])
    for name in [key for key in wide["controller"] if key.endswith("_cm_s")]:
        config["controller"][name] *= config["controller"].get("wide_faster", 1.0)
    print(f"Road: wide ({share:.2f}), {track['road_width_cm']} cm instead of {before['width']}, settings of wide_road")


def choose_method(config, method, base="new", changes=()):
    """Changes the controller settings for this run."""
    settings = config["controller"]
    settings.update(METHODS[base if method == "memory" else method])
    if method == "memory":
        settings.update(MEMORY)
    for change in changes:
        name, _, value = change.partition("=")
        if name not in settings or isinstance(settings[name], list):
            raise ValueError(f"Unknown setting: {name}")
        number = float(value)
        settings[name] = bool(number) if isinstance(settings[name], bool) else number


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
         space=space_pressed, open_capture=None, seconds=None):
    """Returns (number of processed frames, number of confident frames, recorder).
    seconds: stop the car this long after it first moves."""
    highest = min(car_cfg["max_speed_percent"], config["controller"]["speed_max"])
    max_speed = min(max_speed, highest)
    # The extra power in sharp turns comes on top of the maximum speed, up to the car's own limit
    extra = config["controller"]["turn_power_max"] if config["controller"]["use_turn_power"] else 0
    if config["controller"]["use_speed_control"]:
        extra = config["controller"]["power_turn_extra"]
    car_limit = car_cfg["max_speed_percent"]
    car_cfg = {**car_cfg, "max_speed_percent": min(max_speed + extra, car_limit)}   # checked again by CarLink
    if config["controller"]["use_recovery"] or config["controller"]["use_planned_reverse"]:
        car_cfg["reverse_max_percent"] = config["controller"]["recovery_back_percent"]
    check_config(car_cfg)
    size = (config["frame_width"], config["frame_height"])
    detector, controller = LaneDetector(config), Controller(config)
    apart = car_cfg.get("steer_apart", False)
    lock = threading.Lock()             # the steering and the keys never change things together
    quit_steering, crashed = threading.Event(), []
    now = SimpleNamespace(calibrated=False, failed=False, calibration_began=None, frames=0, sure=0, time=0.0,
                          clock_start=None, clock_end=None, way_start=None,     # video times of this run, and cm driven
                          detector=detector, controller=controller, max_speed=max_speed,
                          picture=None, draw=None, window_alive=perf_counter())
    summaries = []
    finished, work = deque(maxlen=30), deque(maxlen=30)     # times, for the FPS; seconds for one frame

    def end_run():
        """Keep the summary of the laps since the last Enter."""
        if now.clock_start is not None:
            summaries.append(now.controller.summary(now.clock_end if now.clock_end is not None else now.time))
            print(f"\n{summaries[-1]}")

    def new_calibration():
        now.detector, now.controller = LaneDetector(config), Controller(config)
        now.controller.speeds.scale = scale[0]

    def steer(car, number, time, image):
        """One frame: detection, control, command. Drawing and saving are done elsewhere."""
        began = perf_counter()
        image = fit(image, size)
        now.time = time
        lane = now.detector.detect(image)
        if lane.calibrated and not now.calibrated and config["controller"].get("use_auto_width"):
            fit_to_road(config, now.detector)
            now.controller = Controller(config)
            now.controller.speeds.scale = scale[0]
        now.calibrated = lane.calibrated
        if now.calibrated:
            now.failed = False
        elif now.calibration_began is None:
            now.calibration_began = time
        elif time - now.calibration_began > CALIBRATION_SECONDS:
            # Forget what was measured in the bad place
            now.failed, now.calibration_began = True, None
            new_calibration()
        controller = now.controller
        controller.max_speed = now.max_speed
        command = controller.update(lane, time)
        command.speed = min(command.speed, car_cfg["max_speed_percent"])
        car.drive(command.wheel, command.speed)
        work.append(perf_counter() - began)

        now.frames += 1
        now.sure += lane.confidence >= config["detector"]["min_confidence"]
        finished.append(perf_counter())
        fps = (len(finished) - 1) / max(finished[-1] - finished[0], 1e-6)
        status = car.status
        if status != "driving":
            command = replace(command, speed=0.0)
            now.detector.prepare()
        controller.sent(time, command.wheel, command.speed)
        if status == "driving" and controller.odometer is not None:
            if now.way_start is None:
                now.way_start = controller.odometer.way
            if now.clock_start is None and abs(controller.odometer.way - now.way_start) > 0.5:
                now.clock_start = time
        ran = 0.0 if now.clock_start is None else (time if now.clock_end is None else now.clock_end) - now.clock_start
        if seconds and now.clock_end is None and ran >= seconds:
            car.stop("time is over")
            now.clock_end = time
        clock = f"{ran:5.1f} s" + (f" / {seconds:g}" if seconds else "") \
            + f"   lap {len(controller.laps.laps) + 1}"
        if config["controller"]["use_lap_memory"] and controller.laps.length:
            clock += "  place " + ("?" if controller.laps.place is None else f"{controller.laps.place:.0f}")
        real = controller.live_speed.value
        details = (f"confidence {lane.confidence:.2f}   {fps:.0f} FPS (video {car.video.fps:.0f}), {1000 * np.mean(work):.0f} ms   "
                   f"max power {now.max_speed:g}%   real speed {'?' if real is None else f'{real:.0f}'} cm/s")
        if config["controller"]["use_speed_control"]:
            straight, bend = controller.speeds.targets()
            details += f", target {controller.speeds.target:.0f} ({straight:.0f} / {bend:.0f})"
        shown = (replace(lane, debug={}), command, now.detector.view, status.upper(), details, clock)

        def draw(picture):
            picture = draw_overlay(picture, *shown[:3])
            write(picture, shown[5], 350, 30, GREEN, 0.8, 2)
            return add_status(picture, *shown[3:5])
        now.picture, now.draw = image, draw
        recorder.add_result(Result(number, command, None, draw))

    def steering_thread(car):
        try:
            while not quit_steering.is_set():
                received = car.video.read(timeout=0.03)
                if received is None:
                    continue
                if perf_counter() - now.window_alive > 1.0 and car.status == "driving":
                    car.stop("window is stuck")         # then the keys do not work either
                with lock:
                    steer(car, *received)
        except BaseException as error:
            crashed.append(error)
            car.stop("program error")

    scale = [1.0]                       # Up / Down with speed control: both target speeds
    message, message_until = "", 0.0
    screen = np.zeros((size[1], size[0], 3), np.uint8)
    recorder = LiveRecorder(folder, name, size, overlay_later=car_cfg.get("overlay_later", False))
    finish_when_window_closes(recorder)
    steering = None
    try:
        video = RecordedVideo(car_cfg["video_url"], recorder.add_frame, open_capture or stream_opener(car_cfg))
        with CarLink(car_cfg, video, space=space) as car:
            if apart:
                steering = threading.Thread(target=steering_thread, args=(car,), name="steering", daemon=True)
                steering.start()
            try:
                while True:
                    now.window_alive = perf_counter()
                    if crashed:
                        raise crashed[0]
                    if not apart:
                        received = car.video.read(timeout=0.03)
                        if received is not None:
                            steer(car, *received)
                    draw, now.draw = now.draw, None
                    if draw is not None:
                        shown = screen = draw(now.picture)
                    elif car.video.age() > car_cfg["stop_after_s"]:
                        waiting = "NO VIDEO YET" if not now.frames else "VIDEO LOST"
                        shown = add_status(screen // 2, waiting, "Is this computer on the car's WiFi? "
                                           "Trying again. Help: python car_tools.py check")
                    else:
                        shown = screen

                    problem = recorder.error or car.network_error
                    if perf_counter() < message_until:
                        problem = message
                    if now.failed or problem:
                        shown = shown.copy()
                    if now.failed:
                        for i, line in enumerate(CANNOT_CALIBRATE):
                            write(shown, line, 10, 160 + 34 * i, RED, 0.85, 2)
                    if problem:
                        write(shown, problem, 10, 110, RED, 0.6, 2)
                    key = window.show(shown)
                    if key == ESC:
                        break
                    if key == SPACE:                    # at once, do not wait for the steering
                        car.stop("Space")
                    elif key != -1:
                        with lock:
                            if key == ENTER:
                                if now.calibrated and car.video.age() < car_cfg["stop_after_s"]:
                                    if car.status != "driving":
                                        end_run()
                                        now.clock_start = now.clock_end = now.way_start = None
                                        now.controller.new_run()
                                    car.start()
                                else:
                                    message = "NOT READY: wait for video and calibration, then press Enter again"
                                    message_until = perf_counter() + 3
                            elif key in (UP, DOWN) and config["controller"]["use_speed_control"]:
                                scale[0] = min(max(scale[0] + (0.1 if key == UP else -0.1), 0.4), 3.0)
                                now.controller.speeds.scale = scale[0]
                            elif key in (UP, DOWN):
                                change = SPEED_STEP if key == UP else -SPEED_STEP
                                now.max_speed = min(max(now.max_speed + change, SPEED_STEP), highest)
                                car_cfg["max_speed_percent"] = min(now.max_speed + extra, car_limit)
                            elif key == ord("0") and car.status != "driving":
                                car.stop("new calibration")
                                new_calibration()
                                now.calibrated, now.failed, now.calibration_began = False, False, None
                    if apart:
                        sleep(WINDOW_EVERY_S)
            finally:
                quit_steering.set()
                if steering is not None:
                    steering.join(timeout=2)
    finally:
        print("Saving the recording...")
        end_run()
        if summaries:
            (Path(folder) / f"{name}_laps.txt").write_text("\n\n".join(summaries) + "\n", encoding="utf-8")
        window.close()
        recorder.close()
    return now.frames, now.sure, recorder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--max-speed", type=float, default=FIRST_MAX_SPEED, metavar="PERCENT")
    parser.add_argument("--method", choices=[*METHODS, "memory"], default="new",
                        help="new = config.json as it is, old = as on 24.12,\n"
                             "memory = lap memory and recovery")
    parser.add_argument("--base", choices=["old", "new"], default="new", help="what --method memory builds on")
    parser.add_argument("--seconds", type=float, metavar="S", help="stop this long after the car first moves")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="change controller settings for this run only")
    parser.add_argument("--fake", nargs="?", const=str(HERE / "videos" / "6.mp4"), metavar="VIDEO")
    args = parser.parse_args()
    if not 0 < args.max_speed <= 100:
        parser.error("--max-speed must be above 0 and up to 100")

    car_cfg = load_car_config()
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    try:
        choose_method(config, args.method, args.base, args.set)
    except ValueError as error:
        parser.error(str(error))
    kind = "race"
    if args.fake:
        from fake_car import fake_config
        car_cfg, kind = fake_config(car_cfg, args.fake), "fake"
    name = f"{kind}_{datetime.now():%Y%m%d_%H%M%S}"
    print(__doc__)
    settings = {"method": args.method, "base": args.base, "seconds": args.seconds, "max_speed": args.max_speed, "config": config, "car_config": car_cfg}
    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / f"{name}_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Method: {args.method}" + (f" on {args.base}" if args.method == "memory" else ""))
    frames, sure, recorder = race(car_cfg, config, args.max_speed, HERE / "output", name, Window("Race"),
                                  seconds=args.seconds)
    print(f"Car stopped. {frames} frames processed, confident {sure / max(frames, 1):.0%}. "
          f"{recorder.saved} frames saved, {recorder.dropped} lost by the recorder.")
    if recorder.saved:
        print(f"Files: {HERE / 'output' / name}*")


if __name__ == "__main__":
    main()
