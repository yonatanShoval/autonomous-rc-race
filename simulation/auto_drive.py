"""The car drives by itself: simulator frame -> lane detector -> controller -> simulator.

  python simulation/auto_drive.py printed            60 seconds on the printed track
  python simulation/auto_drive.py board --show       the board, shown while driving (Q = quit)
  python simulation/auto_drive.py printed --set speed_max=30 look_ahead_cm=9

Only the image reaches the detector and the controller. The true position is used
only afterwards, for the report and the small map.
Saves output/sim_<track>_overlay.mp4 and output/sim_<track>.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from controller import Controller
from drive import MAP_HEIGHT, draw_map, print_results
from lane_detector import LaneDetector
from output import Recorder, draw_overlay
from simulator import Simulator, load_config


def make_config(sim_config, track, changes=()):
    """The normal config.json, plus what we would measure on this car and this road."""
    config = json.loads((HERE.parent / "config.json").read_text())
    car, delay = sim_config["car"], sim_config["delay"]
    for side in ("left", "right"):
        key = f"turning_diameter_{side}_cm"
        config["controller"][key] = car.get(f"believed_diameter_{side}_cm", car[key])
    config["controller"]["delay_s"] = delay["command_s"] + delay["video_s"] + car["steering_response_s"]
    config["controller"]["speed_points"] = car.get("believed_speed_points") or car.get("speed_points", [[0, 0], [100, car["max_speed_cm_s"]]])
    camera = sim_config["camera"]       # the row of the horizon depends on how the camera is mounted
    config["camera"]["horizon_row"] = (camera["height"] - 1) / 2 \
        - camera["focal_px"] * np.tan(np.radians(camera["pitch_down_deg"]))
    config["controller"]["camera_to_rear_axle_cm"] = sim_config["camera"]["forward_cm"]
    if "lane_width_cm" in sim_config["tracks"][track]:
        config["track"]["road_width_cm"] = sim_config["tracks"][track]["lane_width_cm"]
    for change in changes:
        key, value = change.split("=")
        part = next((p for p in ("controller", "detector") if key in config[p]), None)
        if part is None:
            sys.exit(f"Unknown setting: {key}")
        config[part][key] = float(value)
    return config


def draw_race(view, sim, exits):
    """Laps, lap time and off-track, at the top right of the camera view."""
    referee, out = sim.referee, sim.referee.out
    clean = sum(ok for _, ok in referee.laps)
    now = sim.car.time - referee.lap_start if referee.lap_start is not None else 0.0
    last = f"{referee.laps[-1][0]:.1f} s" if referee.laps else "-"
    view[:76, 548:] = view[:76, 548:] // 3
    lines = [f"Laps: {len(referee.laps)} (clean {clean})   {sim.car.time:.0f} s",
             f"This lap: {now:.1f} s   last: {last}", f"Off track: {exits} times"]
    for i, text in enumerate(lines):
        cv2.putText(view, text, (558, 22 + 23 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (90, 255, 90), 1, cv2.LINE_AA)
    if out["one_wheel"]:
        cv2.putText(view, "WHOLE CAR OUT" if out["whole_car"] else "WHEEL OUT", (300, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)


def drive(track, seconds=60, changes=(), profile=None, save=True, show=False,
          stop_when_out=False, start_cm=None, laps=None, disturb=None, reverse=False):
    """One run. Returns the simulator, the places where a wheel left the road,
    the share of frames with a reliable detection, and how many times it was lost.
    disturb: function that changes the simulated car, unknown to the controller."""
    sim_config = load_config(profile=profile)
    if start_cm is not None:            # start in the middle of the lap, to test one place
        sim_config["rules"]["start_behind_line_cm"] = -start_cm
    if reverse:
        sim_config["tracks"][track]["reverse_direction"] ^= True
    config = make_config(sim_config, track, changes)
    if disturb:
        disturb(sim_config)
    sim = Simulator(track, sim_config)
    detector, controller = LaneDetector(config), Controller(config)
    frame = sim.reset()

    scale = MAP_HEIGHT / sim.track.image.shape[0]
    small = cv2.resize(sim.track.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = small[:, :small.shape[1] // 2 * 2]          # video needs an even width
    recorder = Recorder(HERE.parent / "output", f"sim_{track}", 1 / sim.dt,
                        (sim.camera.w + small.shape[1], MAP_HEIGHT)) if save else None
    exits, was_out, sure, stopped, lost, state = [], False, 0, 0, 0, ""
    count = int(seconds / sim.dt)
    for number in range(count):
        time = number * sim.dt
        lane = detector.detect(frame)
        command = controller.update(lane, time)
        controller.sent(time, command.wheel, command.speed)
        sure += command.state == "driving"
        lost += state == "driving" and command.state != "driving"
        state = command.state
        if save or show:
            view = draw_overlay(frame, lane, command, detector.view)
            draw_race(view, sim, len(exits))
            view = np.hstack([view, draw_map(sim, small, sim.track.px_per_cm * scale)])
            if save:
                recorder.add(time, number, command, view)
            if show:
                cv2.imshow("Simulator", view)
                if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")) or \
                        cv2.getWindowProperty("Simulator", cv2.WND_PROP_VISIBLE) < 1:
                    break
        frame = sim.step(command.wheel, command.speed)

        out = sim.referee.out["one_wheel"]
        if out and not was_out:
            x, y = sim.car.body_center()
            exits.append({"time": round(time, 1), "x_cm": round(x), "y_cm": round(y),
                          "along_cm": round(sim.referee.s),
                          "side": "right" if sim.referee.offset > 0 else "left"})
        was_out = out
        sim.controller = controller
        stopped = stopped + 1 if command.speed == 0 else 0
        if stop_when_out and sim.referee.out["whole_car"]:
            break
        if laps and len(sim.referee.laps) >= laps:
            break
        if stopped > 5 / sim.dt:
            print("The car has stood still for 5 seconds, ending the run")
            break
    if save:
        recorder.close()
    return sim, exits, sure / (number + 1), lost


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("track", nargs="?", default="printed", choices=["printed", "board", "board_real", "board1", "board2", "board3"])
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--start", type=float, metavar="CM", help="start this far after the start line")
    parser.add_argument("--reverse", action="store_true", help="drive in the other direction")
    parser.add_argument("--profile", choices=["default", "wide_turning", "real_car", "real_car_worse", "second_car"], help="which car to simulate")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="change controller settings for this run only")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    sim, exits, sure, lost = drive(args.track, args.seconds, args.set, args.profile,
                             not args.no_save, args.show, start_cm=args.start, reverse=args.reverse)
    print(f"\n=== {args.track} {args.profile or ''} {' '.join(args.set)}")
    print_results(sim)
    print(f"Progress: {sim.referee.progress / sim.track.length:.2f} laps of {sim.track.length:.0f} cm, "
          f"reliable detection in {sure:.1%} of frames, lost {lost} times")
    print(f"A wheel left the road {len(exits)} times:")
    for place in exits:
        print(f"   {place['time']} s: x={place['x_cm']} y={place['y_cm']} cm, "
              f"{place['along_cm']} cm after the start line, {place['side']} side")


if __name__ == "__main__":
    main()
