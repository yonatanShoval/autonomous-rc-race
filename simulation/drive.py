"""Drive the simulated car with the keyboard.

    python simulation/drive.py            printed track
    python simulation/drive.py board      white board
    python simulation/drive.py board_real the lecturer's board
    python simulation/drive.py board1     white board #1
"""
import ctypes
import math
import sys
import time

import cv2
import numpy as np

from simulator import Simulator

WINDOW = "RC car simulator"
KEYS = {"left": (0x25, 0x41), "right": (0x27, 0x44),       # arrows or A D W S
        "up": (0x26, 0x57), "down": (0x28, 0x53), "stop": (0x20,)}
MAP_HEIGHT = 478


def held_keys():
    """Keys that are down right now (Windows). Works in any keyboard language."""
    user32 = ctypes.windll.user32
    title = ctypes.create_unicode_buffer(100)
    user32.GetWindowTextW(user32.GetForegroundWindow(), title, 100)
    if title.value != WINDOW:              # another window is in front
        return set()
    return {name for name, codes in KEYS.items()
            if any(user32.GetAsyncKeyState(code) & 0x8000 for code in codes)}


def approach(value, target, step):
    return value + max(-step, min(step, target - value))


def draw_map(sim, background, scale):
    """Small top view with the car's true position."""
    view = background.copy()
    x, y, heading = sim.car.pose
    c, s = math.cos(heading), math.sin(heading)
    half, length = sim.cfg["car"]["width_cm"] / 2, sim.cfg["car"]["length_cm"]
    back = -(length - sim.cfg["car"]["wheelbase_cm"]) / 2
    corners = [(x + f * c - r * s, y + f * s + r * c)
               for f, r in ((back, -half), (back, half), (back + length, half),
                            (back + length, -half))]
    out = sim.referee.out[sim.cfg["rules"]["off_track_rule"]]
    cv2.fillPoly(view, [np.int32(np.array(corners) * scale)],
                 (0, 0, 255) if out else (0, 255, 0), cv2.LINE_AA)
    return view


def draw_text(frame, sim, wheel, speed, fps):
    r = sim.results()
    last = f"{r['lap_times_s'][-1]:.1f} s" if r["laps"] else "-"
    lines = [f"Wheel: {wheel:.0f}%   Speed: {speed:.0f}%   {fps:.0f} FPS",
             f"Laps: {r['laps']} (clean {r['clean_laps']})   last lap: {last}",
             f"From center: {r['center_offset_cm']:+.1f} cm (+ = right)"]
    frame[:88, :400] = frame[:88, :400] // 3          # dark box behind the text
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (90, 255, 90), 1, cv2.LINE_AA)
    if any(r["out_now"].values()):
        text = "WHOLE CAR OUT" if r["out_now"]["whole_car"] else "WHEEL OUT"
        cv2.putText(frame, text, (300, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (0, 0, 255), 3, cv2.LINE_AA)


def print_results(sim):
    r = sim.results()
    print(f"\nTime: {r['time_s']} s   laps: {r['laps']}   clean laps: {r['clean_laps']}")
    print(f"Lap times (s): {r['lap_times_s']}")
    print(f"Distance from center: mean {r['mean_distance_cm']:.1f} cm, "
          f"max {r['max_distance_cm']:.1f} cm")
    for rule in ("one_wheel", "whole_car"):
        print(f"Off track, rule {rule}: {r['exits'][rule]} times, {r['out_time_s'][rule]} s")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "printed"
    if name not in ("printed", "board", "board_real", "board1"):
        sys.exit(__doc__)
    if sys.platform != "win32":
        sys.exit("Keyboard driving currently works on Windows only.")

    sim = Simulator(name)
    frame = sim.reset()
    h, w = sim.track.image.shape[:2]
    small = cv2.resize(sim.track.image, (w * MAP_HEIGHT // h, MAP_HEIGHT),
                       interpolation=cv2.INTER_AREA)
    scale = sim.track.px_per_cm * MAP_HEIGHT / h

    print("Click the video window. Left/Right = steer, Up/Down = speed, "
          "Space = stop, R = restart, Q or Esc = quit")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    wheel, speed, fps = 50.0, 0.0, 1 / sim.dt
    last = time.perf_counter()
    while True:
        keys = held_keys()
        target = 50 + 50 * (("right" in keys) - ("left" in keys))
        wheel = approach(wheel, target, 300 * sim.dt)      # full lock in 0.17 s
        speed += 40 * sim.dt * (("up" in keys) - ("down" in keys))
        speed = 0.0 if "stop" in keys else min(100.0, max(0.0, speed))

        frame = sim.step(wheel, speed)
        draw_text(frame, sim, wheel, speed, fps)
        cv2.imshow(WINDOW, np.hstack([frame, draw_map(sim, small, scale)]))

        left = sim.dt - (time.perf_counter() - last)
        key = cv2.waitKey(max(1, int(left * 1000))) & 0xFF
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / (now - last)
        last = now
        if key in (27, ord("q"), ord("Q")) or \
                cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("r"), ord("R")):
            print_results(sim)
            sim.reset()
            wheel, speed = 50.0, 0.0
    cv2.destroyAllWindows()
    print_results(sim)


if __name__ == "__main__":
    main()
