"""Short guided tests with the real car. Do them in this order:

  python car_tools.py check      is everything connected? If not, what is wrong
  python car_tools.py record     saves 30 seconds of video, the car does not drive
  python car_tools.py lowest     the lowest motor value that moves the car
  python car_tools.py circles    a slow full circle left, then right, and the road width
  python car_tools.py delay      NOT READY YET

Add --fake to rehearse without a car. Then the real settings do not change.

Keys (click the video window first):
  Space = STOP (works from any window)    Esc = quit    Enter = continue
Numbers are typed in the video window too.

Results are saved in car_config.json, config.json and simulation/config.toml,
only after you confirm. Every result is also added to output/car_measurements.txt.
"""
import argparse
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import tomllib
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlparse

import cv2
import numpy as np

from car_link import (DOWN, ENTER, ESC, SPACE, THROTTLE_STOP, UP, CarLink, CarVideo, build_packet,
                      check_config, load_car_config, open_stream, space_pressed)
from live import GRAY, RED, WHITE, LiveRecorder, RecordedVideo, Window, finish_when_window_closes, fit, write

HERE = Path(__file__).parent
SIZE = (848, 478)
TEXT_ROWS = 6
MOST_STEPS = 25             # the tests never send more than 128 + 25 to the motor
CIRCLE_SECONDS = 20         # a circle stops by itself after this time
RAMP_SECONDS = 1.5          # `lowest`: time at each motor value
FLASHES, HOPS = 10, 5


class Quit(Exception):
    """Esc was pressed."""


class Stopped(Exception):
    """Space was pressed: a series of short drives must not continue."""


# ---------- Saving numbers without touching the rest of the file ----------

def replace_file(path, text):
    """Write a second file and then swap, so a crash cannot leave half a file."""
    new = path.with_name(path.name + ".new")
    new.write_bytes(text.encode("utf-8"))
    os.replace(new, path)


def save_json(path, values):
    text = path.read_bytes().decode("utf-8")
    for name, value in values.items():
        text, count = re.subn(rf'("{name}"\s*:\s*)("[^"]*"|[-\d.]+)',
                              lambda m: m[1] + json.dumps(value), text)
        if count != 1:
            raise ValueError(f"{path.name}: found {name} {count} times")
    json.loads(text)
    replace_file(path, text)


def save_toml(path, section, values):
    text = path.read_bytes().decode("utf-8")
    start = re.search(rf"^\[{re.escape(section)}\]", text, re.M)
    if not start:
        raise ValueError(f"{path.name}: no section [{section}]")
    following = re.search(r"^\[", text[start.end():], re.M)
    end = start.end() + following.start() if following else len(text)
    part = text[start.end():end]
    for name, value in values.items():
        def new_line(match):
            comment = re.sub(r"GUESS|MEASURED [\d-]+", f"MEASURED {datetime.now():%Y-%m-%d}", match[3])
            return f"{match[1]}{value}{comment}"
        part, count = re.subn(rf"^({name}\s*=\s*)([-\d.]+)([^\r\n]*)", new_line, part, flags=re.M)
        if count != 1:
            raise ValueError(f"{path.name}: found {name} {count} times in [{section}]")
    text = text[:start.end()] + part + text[end:]
    tomllib.loads(text)
    replace_file(path, text)


class Settings:
    """The three settings files. In a rehearsal these are copies."""

    def __init__(self, folder=HERE):
        self.folder = Path(folder)
        self.car = load_car_config(self.folder / "car_config.json")
        check_config(self.car)

    def log(self, text):
        folder = self.folder / "output"
        folder.mkdir(exist_ok=True)
        with open(folder / "car_measurements.txt", "a", encoding="utf-8") as file:
            file.write(f"{datetime.now():%Y-%m-%d %H:%M}  {text}\n")

    def save(self, title, car=None, controller=None, simulation=None):
        """simulation: {section: {name: value}}. Returns lines that tell what was saved."""
        self.log(f"{title}: {car or ''} {controller or ''} {simulation or ''}")
        if car:
            check_config({**self.car, **car})
        jobs = []
        if car:
            jobs.append(("car_config.json", lambda path: save_json(path, car), car))
        if controller:
            jobs.append(("config.json", lambda path: save_json(path, controller), controller))
        for section, values in (simulation or {}).items():
            jobs.append(("simulation/config.toml",
                         lambda path, s=section, v=values: save_toml(path, s, v), values))
        lines = []
        for name, job, values in jobs:
            shown = ", ".join(f"{k} = {v}" for k, v in values.items())
            try:
                job(self.folder / name)
                lines.append(f"Saved in {name}: {shown}")
            except (OSError, ValueError) as error:
                lines.append(f"NOT SAVED in {name}, write it by hand: {shown} ({error})")
        self.car = load_car_config(self.folder / "car_config.json")
        print(*lines, sep="\n")
        return lines


# ---------- Driving and asking, all in one window ----------

def direction(cfg):
    """1 if larger motor values drive forward, -1 if smaller ones do."""
    return 1 if cfg["throttle_full"] > THROTTLE_STOP else -1


def tool_limits(cfg):
    """The same car, but Speed % covers exactly the motor steps 1..MOST_STEPS."""
    way = direction(cfg)
    return {**cfg, "throttle_lowest_moving": THROTTLE_STOP + way,
            "throttle_full": THROTTLE_STOP + way * MOST_STEPS, "max_speed_percent": 100}


class Screen:
    def __init__(self, car, window):
        self.car, self.window = car, window
        self.picture = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        self.way = direction(car.cfg)

    def step(self, lines):
        """Shows the newest picture and the text. Returns the key, or -1."""
        frame = self.car.video.read(timeout=0.02)
        if frame is not None:
            self.picture = fit(frame[2], SIZE)
        screen = np.zeros((SIZE[1] + 28 * TEXT_ROWS + 10, SIZE[0], 3), np.uint8)
        screen[:SIZE[1]] = self.picture
        if self.car.video.age() > self.car.cfg["stop_after_s"]:
            screen[:SIZE[1]] //= 3
            write(screen, "NO VIDEO", 300, 250, RED, 1.5, 3)
        if self.car.network_error:
            write(screen, self.car.network_error, 10, 30, RED)
        for i, line in enumerate(lines):
            width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
            write(screen, line, 10, SIZE[1] + 28 + 28 * i, size=0.55 * min(1, (SIZE[0] - 20) / max(width, 1)))
        write(screen, "SPACE = STOP   Esc = quit", SIZE[0] - 230, 20, GRAY, 0.45)
        key = self.window.show(screen)
        if key == SPACE:
            self.car.stop("Space")
        elif key == ESC:
            raise Quit
        return key

    def ask(self, lines, keys=(ENTER,)):
        while True:
            key = self.step(lines)
            if key in keys:
                return key

    def ask_number(self, lines, low, high, suggested=None):
        """The user types a number, or accepts the suggested one with Enter."""
        typed, problem = "", ""
        while True:
            shown = typed or (f"{suggested}   (Enter = accept, or type another number)"
                              if suggested is not None else "")
            key = self.step([*lines, f"> {shown}", problem])
            if key == 8:                                    # Backspace
                typed = typed[:-1]
            elif 0 < key < 128 and chr(key) in "0123456789.":
                typed += chr(key)
            elif key == ENTER and (typed or suggested is not None):
                try:
                    number = float(typed or suggested)
                except ValueError:
                    number = float("nan")
                if low <= number <= high:
                    return number
                typed, problem = "", f"Please type a number from {low} to {high}"

    def drive(self, wheel, steps, seconds, lines, stop_keys=(), ramp=None, adjust=False):
        """Drive with a fixed motor value, `steps` away from stop.
        ramp: one step more every `ramp` seconds. adjust: Up/Down change the steps.
        Returns (why it ended, steps). The car is always stopped at the end."""
        car, first, began = self.car, steps, perf_counter()
        car.start()
        try:
            while perf_counter() - began < seconds:
                if ramp:
                    steps = min(first + int((perf_counter() - began) / ramp), MOST_STEPS)
                car.drive(wheel, 100 * (steps - 1) / (MOST_STEPS - 1) + 0.001)
                key = self.step([*lines, f"motor value {THROTTLE_STOP + self.way * steps}"])
                if key == SPACE:
                    return "Space", steps
                if key in stop_keys:
                    return "key", steps
                if adjust and key in (UP, DOWN):
                    steps = min(max(steps + (1 if key == UP else -1), 1), MOST_STEPS)
                # The control thread needs a moment to begin
                if perf_counter() - began > 0.2 and car.status in ("Space", "video lost"):
                    return car.status, steps
            return "time", steps
        finally:
            car.stop("test step finished")


def confirm_and_save(screen, settings, title, lines, **values):
    if screen.ask([*lines, "Enter = save    2 = do not save"], (ENTER, ord("2"))) == ENTER:
        result = settings.save(title, **values)
    else:
        settings.log(f"{title} (not saved): {values}")
        result = ["Not saved in the settings."]
    screen.ask([*result, "Enter = continue"])


# ---------- (a) connection check ----------

def say(state, text, *advice):
    print(f"[{state}] {text}")
    for line in advice:
        print(f"          {line}")


def run(*command):
    """The output of a Windows command, or nothing if it fails."""
    try:
        return subprocess.run(command, capture_output=True, timeout=8).stdout.decode("ascii", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def network_ok(cfg):
    """Finds the first thing that is wrong between this computer and the car."""
    ip, url = cfg["car_ip"], urlparse(cfg["video_url"])
    wifi = re.search(r"^\s*SSID\s*:\s*(.+?)\s*$", run("netsh", "wlan", "show", "interfaces"), re.M)
    say("info", f"WiFi network: {wifi[1] if wifi else 'unknown, or not connected'}")

    if url.hostname != ip:
        say("PROBLEM", f"car_ip is {ip}, but video_url has the address {url.hostname}",
            "Write the same address in both, in car_config.json.")
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as test:
            test.connect((ip, cfg["control_port"]))         # sends nothing, only finds the way
            mine = test.getsockname()[0]
    except OSError:
        say("PROBLEM", "This computer is not connected to any network",
            "Turn on the car, wait 30 seconds, and connect to the car's WiFi.")
        return False
    same_network = mine.split(".")[:3] == ip.split(".")[:3]
    gateways = re.findall(r"^\s*0\.0\.0\.0\s+0\.0\.0\.0\s+([\d.]+)\s", run("route", "print", "-4", "0.0.0.0"), re.M)
    if not same_network:
        say("PROBLEM", f"This computer's address is {mine}, but the car's address is {ip}",
            "Most likely this is not the car's WiFi. Connect to the car's WiFi.",
            f"If it IS the car's WiFi, the car has another address, probably {' or '.join(gateways) or 'unknown'}.",
            "Then write it in car_config.json, in car_ip and in video_url.")
    else:
        say("OK", f"On the car's network. This computer: {mine}, car: {ip}")

    ping = "TTL=" in run("ping", "-n", "2", "-w", "1000", ip).upper()
    say("OK" if ping else "info", "The car answers to ping" if ping else "The car does not answer to ping")

    port = url.port or 554
    try:
        socket.create_connection((ip, port), timeout=3).close()
        say("OK", f"The video port {port} is open")
        return True
    except ConnectionRefusedError:
        say("PROBLEM", f"{ip} answers, but its video port {port} is closed",
            "Restart the car. Close the phone app and VLC, they may be using the video.",
            "If it still fails: is this really the car's address?")
    except OSError:
        if same_network:
            say("PROBLEM", f"No answer from {ip}, video port {port}",
                "Is the car on and close? Is its battery charged?",
                "Turn off a VPN if there is one. Restart the car and connect to its WiFi again.")
    return False


def control_port_refused(cfg):
    """UDP has no answers, but a computer may report that nobody listens there."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as test:
        test.settimeout(0.5)
        try:
            test.connect((cfg["car_ip"], cfg["control_port"]))
            for _ in range(3):
                test.send(build_packet(cfg["steering_center"], THROTTLE_STOP))
                sleep(0.05)
            test.recv(100)
        except TimeoutError:
            return False
        except OSError:
            return True
    return False


def check(settings, connect, folder):
    cfg = settings.car
    if not network_ok(cfg):
        return False
    print("Opening the video, up to 10 seconds...")
    with connect() as screen:
        video = screen.car.video
        if video.read(timeout=15) is None:
            say("PROBLEM", "The video port is open, but no picture arrives",
                f"Try this address in VLC (Media > Open Network Stream): {cfg['video_url']}",
                "If VLC works, close it and run this check again.",
                "If VLC fails too, video_url in car_config.json is wrong, or the car must restart.")
            return False
        until = perf_counter() + 3
        while perf_counter() < until:
            screen.step(["Measuring the video for 3 seconds. The car does not move."])
        frame = video.read(timeout=1)
        if frame is None:
            say("PROBLEM", "The video started and then stopped", "Bring the car closer, and check its battery.")
            return False
        height, width = frame[2].shape[:2]
        picture = folder / f"check_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imencode(".jpg", frame[2])[1].tofile(picture)       # works with Hebrew folder names too
        say("OK", f"Video: {width}x{height}, {video.fps:.0f} FPS. Picture saved: {picture}")
        if abs(width / height - SIZE[0] / SIZE[1]) > 0.03:
            say("WARNING", f"The shape of the picture is not like the practice videos ({SIZE[0]}x{SIZE[1]})",
                "The lane detector may measure wrong. Tell Claude about it.")
        if video.fps < 15:
            say("WARNING", "The video is slow. Bring the car closer, away from other WiFi networks.")
        if control_port_refused(cfg):
            say("WARNING", f"The car reports that nobody listens on control port {cfg['control_port']}",
                "Check control_port in car_config.json.")

        while True:
            screen.ask(["Steering test. The motor stays off.", "Look at the front wheels.", "Enter = start"])
            screen.car.start()
            for wheel, name, seconds in ((0, "LEFT", 1.5), (100, "RIGHT", 1.5), (50, "STRAIGHT", 0.7)):
                until = perf_counter() + seconds
                while perf_counter() < until:
                    screen.car.drive(wheel, 0)
                    screen.step([f"The wheels must now turn {name}"])
            screen.car.stop("test step finished")
            key = screen.ask(["What did the front wheels do?", "1 = first left, then right (correct)",
                              "2 = first right, then left", "3 = nothing", "4 = show me again"],
                             tuple(map(ord, "1234")))
            if key != ord("4"):
                break
        if key == ord("3"):
            say("PROBLEM", "Video works, but the car does not react to commands",
                "Close the phone app, restart the car, and run this check again.",
                f"Then check control_port in car_config.json (now {cfg['control_port']}).")
            return False
        if key == ord("2"):
            confirm_and_save(screen, settings, "Steering direction", ["Left and right are switched."],
                             car={"steering_full_left": cfg["steering_full_right"],
                                  "steering_full_right": cfg["steering_full_left"]})
        say("OK", "Steering works")
        say("OK", "EVERYTHING IS CONNECTED")
        return True


# ---------- (b) circles ----------

def lowest_steps(cfg):
    return min(abs(cfg["throttle_lowest_moving"] - THROTTLE_STOP), MOST_STEPS)


def circles(settings, connect, folder):
    with connect() as screen:
        cfg, diameters = settings.car, {}
        steps = lowest_steps(cfg)
        between = screen.ask_number(["Measure on the car: the distance between the MIDDLES of the",
                                     "two rear wheels, in cm. It is used to calculate the circle."], 1, 30)
        for wheel, side in ((0, "left"), (100, "right")):
            while True:
                screen.ask([f"Full circle to the {side.upper()}. Free floor needed: 1 x 1 m.",
                            "Put tape under the OUTER rear wheel. Then: Enter = drive",
                            "SPACE = stop when the circle is closed",
                            "Up / Down = faster / slower, if it does not move"])
                why, steps = screen.drive(wheel, steps, CIRCLE_SECONDS, [f"Circle {side.upper()}    SPACE = stop",
                                                                         "Up / Down = faster / slower"],
                                          adjust=True)
                note = {"Space": "Stopped.", "time": f"Stopped by itself after {CIRCLE_SECONDS} seconds.",
                        "video lost": "VIDEO WAS LOST, so the car stopped."}[why]
                if screen.ask([note, "Enter = I can measure this circle    2 = drive again"],
                              (ENTER, ord("2"))) == ENTER:
                    break
            outer = screen.ask_number([f"{side.upper()}: diameter of the circle that the OUTER rear wheel",
                                       "made, in cm (from one side to the opposite side):"], 5, 200)
            diameters[side] = round(max(outer - between, 1), 1)
        values = {f"turning_diameter_{side}_cm": value for side, value in diameters.items()}
        confirm_and_save(screen, settings, "Turning circles",
                         [f"Middle of the car: left {diameters['left']} cm, right {diameters['right']} cm"],
                         controller=values, simulation={"car_profiles.default": values})
        road_width(screen, settings)
    return True


def road_width(screen, settings):
    """config.json has one road width, for the track we drive on. The simulation
    has a road width only for the boards; the printed track is measured from its image."""
    key = screen.ask(["ROAD WIDTH. Which track will the car drive on?", "1 = the printed track",
                      "2 = the lecturer's board    3 = I cannot measure now"], tuple(map(ord, "123")))
    if key == ord("3"):
        return
    width = round(screen.ask_number(["Measure on a straight part, straight across the road, in cm:",
                                     "from the inner side of one edge line to the inner side of the other."],
                                    4, 60), 1)
    board = {"tracks.board_real": {"lane_width_cm": width}} if key == ord("2") else None
    confirm_and_save(screen, settings, "Road width", [f"Road width: {width} cm"],
                     controller={"road_width_cm": width}, simulation=board)


# ---------- (c) delay ----------

def flash_delay(screen, look_at_screen=lambda value: None):
    """The window turns black and white, the car films it, and we measure how long
    it takes until the change arrives. Returns seconds, or None if it is not visible."""
    video, window = screen.car.video, screen.window

    def flash(value):
        picture = np.full((SIZE[1] + 28 * TEXT_ROWS + 10, SIZE[0], 3), value, np.uint8)
        write(picture, "Keep the car still, looking at this window", 200, 30, (128,) * 3)
        began = perf_counter()
        look_at_screen(value)
        if window.show(picture) == ESC:
            raise Quit
        return began

    def brightness(timeout=0.02):
        frame = video.read(timeout)
        window_key = cv2.waitKey(1) if isinstance(window, Window) else -1
        if window_key == ESC:
            raise Quit
        if frame is None:
            return None
        height, width = frame[2].shape[:2]
        return float(frame[2][height // 4:height * 3 // 4, width // 4:width * 3 // 4].mean())

    def watch(seconds):
        """The last brightness values, after the picture became steady."""
        values, until = [], perf_counter() + seconds
        while perf_counter() < until:
            value = brightness()
            if value is not None:
                values.append(value)
        return float(np.median(values[-8:])) if values else 0.0

    flash(255)
    light = watch(1.5)
    flash(0)
    dark = watch(1.5)
    if light - dark < 15:
        return None
    delays, rng = [], np.random.default_rng()
    for i in range(FLASHES):
        white = i % 2 == 0
        began = flash(255 if white else 0)
        while perf_counter() - began < 1.5:
            value = brightness()
            if value is not None and (value > (light + dark) / 2) == white:
                delays.append(perf_counter() - began)
                break
        watch(0.5 + 0.3 * rng.random())         # let the camera adapt, at irregular times
    print("Video delays (ms):", *[round(d * 1000) for d in delays])
    return statistics.median(delays) if len(delays) >= FLASHES * 0.7 else None


def small_gray(image):
    small = cv2.resize(image, (106, 60), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def start_delay(screen, steps):
    """A very short drive. Seconds from the command until the picture moves, or None."""
    car = screen.car
    car.stop("waiting")
    sleep(0.1)                                  # the status now belongs to this drive
    still, until = [], perf_counter() + 1.5
    while perf_counter() < until:
        frame = car.video.read(timeout=0.02)
        if frame is not None:
            still.append(small_gray(frame[2]))
        screen.step(["Do not touch the car. It will move a few cm.    SPACE = stop everything"])
        if car.status == "Space":
            raise Stopped
    if len(still) < 6:
        return None
    before = still[-1]
    noise = max(float(np.abs(picture - before).mean()) for picture in still[-6:-1])
    limit = max(2.5 * noise, 1.5)
    began = perf_counter()
    car.start()
    try:
        while perf_counter() - began < 1.0:
            car.drive(50, 100 * (steps - 1) / (MOST_STEPS - 1) + 0.001)
            frame = car.video.read(timeout=0.02)
            if perf_counter() - began > 0.1 and car.status == "Space":
                raise Stopped
            if frame is not None and np.abs(small_gray(frame[2]) - before).mean() > limit:
                return perf_counter() - began
    finally:
        car.stop("test step finished")
    return None


def delay(settings, connect, folder, look_at_screen=lambda value: None):
    with connect() as screen:
        while True:
            screen.ask(["VIDEO DELAY. The car does not move.",
                        "Put the car 15-20 cm in front of this window, so that it sees only the window.",
                        "Set the laptop screen to full brightness.", "Enter = start (about 15 seconds)"])
            video_s = flash_delay(screen, look_at_screen)
            look_at_screen(None)
            if video_s is not None:
                break
            if screen.ask(["The car did not see the window change. Move it closer.",
                           "Enter = try again    2 = type a number that you measured"],
                          (ENTER, ord("2"))) == ord("2"):
                break
        video_ms = screen.ask_number(["Video delay, in milliseconds:"], 10, 3000,
                                     None if video_s is None else round(video_s * 1000))

        steps, times = lowest_steps(settings.car), []
        while True:
            screen.ask([f"CONTROL DELAY. The car makes {HOPS} very short drives, about 50 cm together.",
                        "Put it on the floor, 1 m free in front. It must see furniture, not an empty wall.",
                        f"Nobody moves in front of it. Motor value {THROTTLE_STOP + screen.way * steps}.",
                        "Enter = start"])
            try:
                times = [t for t in (start_delay(screen, steps) for _ in range(HOPS)) if t is not None]
            except Stopped:
                continue                        # back to "Enter = start"
            print("Command until the picture moves (ms):", *[round(t * 1000) for t in times])
            if len(times) >= 3:
                break
            key = screen.ask([f"The car was seen moving only {len(times)} times out of {HOPS}.",
                              "Enter = try again, one motor step stronger    2 = type a number"],
                             (ENTER, ord("2")))
            if key == ord("2"):
                break
            steps = min(steps + 1, MOST_STEPS)
        # The picture shows the movement only after the video delay
        found = round(statistics.median(times) * 1000 - video_ms) if len(times) >= 3 else None
        command_ms = screen.ask_number(["Control delay, in milliseconds.",
                                        "The measured number also includes the time the motor needs to start."],
                                       0, 2000, None if found is None else max(found, 0))
        confirm_and_save(screen, settings, "Delay",
                         [f"Video {video_ms:.0f} ms, control {command_ms:.0f} ms, "
                          f"together {video_ms + command_ms:.0f} ms"],
                         simulation={"delay": {"video_s": round(video_ms / 1000, 3),
                                               "command_s": round(command_ms / 1000, 3)}})
    return True


# ---------- (d) lowest speed ----------

def lowest(settings, connect, folder):
    with connect() as screen:
        found = []
        while len(found) < 3:
            screen.ask([f"LOWEST SPEED, round {len(found) + 1} of 3. 1 m of free floor in front of the car.",
                        "The motor gets slowly stronger. Press Enter at the moment the car moves.",
                        "Enter = start"])
            why, steps = screen.drive(50, 1, RAMP_SECONDS * MOST_STEPS,
                                      ["Press Enter when the car MOVES    (SPACE = stop, not counted)"],
                                      stop_keys=(ENTER,), ramp=RAMP_SECONDS)
            if why == "key":
                if not found and screen.ask(["Did it drive forward?", "1 = forward    2 = backward"],
                                            (ord("1"), ord("2"))) == ord("2"):
                    screen.way = -screen.way
                    screen.car.cfg.update(throttle_lowest_moving=THROTTLE_STOP + screen.way,
                                          throttle_full=THROTTLE_STOP + screen.way * MOST_STEPS)
                    continue                    # start again in the other direction
                found.append(steps)
            elif screen.ask(["Not counted: " + {"time": "the car did not move, even at the highest test value.",
                                                "Space": "you stopped it.",
                                                "video lost": "the video was lost."}[why],
                             "Enter = try again"]) == ENTER:
                continue
        way = screen.way
        typed = screen.ask_number([f"Motor values that moved it: "
                                   f"{', '.join(str(THROTTLE_STOP + way * s) for s in found)}",
                                   "Lowest value that always moves the car (the strongest of the three):"],
                                  *sorted((THROTTLE_STOP + way, THROTTLE_STOP + way * MOST_STEPS)),
                                  THROTTLE_STOP + way * max(found))
        value = int(round(typed))
        values, lines = {"throttle_lowest_moving": value}, [f"Lowest motor value: {value}"]
        full = settings.car["throttle_full"]
        if (full - value) * way <= 0:           # wrong direction, or lower than the lowest
            values["throttle_full"] = value + way * 6
            lines.append(f"throttle_full was {full}, too low for this car. New: {value + way * 6}")
        confirm_and_save(screen, settings, "Lowest speed", lines, car=values)
    return True


# ---------- (e) record ----------

def record(settings, window, folder, seconds, open_capture=open_stream):
    """Only video. No commands are sent, so the car cannot move."""
    recorder = LiveRecorder(folder, f"record_{datetime.now():%Y%m%d_%H%M%S}")
    finish_when_window_closes(recorder)
    video = RecordedVideo(settings.car["video_url"], recorder.add_frame, open_capture)
    picture, first = np.zeros((SIZE[1], SIZE[0], 3), np.uint8), None
    try:
        while first is None or perf_counter() - first < seconds:
            frame = video.read(timeout=0.03)
            if frame is not None:
                first = first or perf_counter()
                picture = fit(frame[2], SIZE)
            shown = picture.copy()
            left = f"RECORDING, {seconds - (perf_counter() - first):.0f} s left" if first else "Waiting for video..."
            write(shown, recorder.error or left + "    Esc = finish now", 10, 30, RED, 0.8, 2)
            if first and video.age() > 1:
                write(shown, "NO VIDEO", 300, 250, RED, 1.5, 3)
            if window.show(shown) == ESC:
                break
    finally:
        video.close()
        recorder.close()
        window.close()
    if not recorder.saved:
        print("Nothing was recorded. Run: python car_tools.py check")
        return False
    print(f"Saved {recorder.saved} frames at {recorder.fps:.1f} FPS: {recorder.original_path}")
    return recorder.error is None


# ---------- start ----------

class Connection:
    """Opens the car and the window. Whatever happens, the car is stopped at the end."""

    def __init__(self, settings, window=Window, open_capture=open_stream, space=space_pressed):
        self.settings, self.window = settings, window
        self.open_capture, self.space = open_capture, space

    def __call__(self):
        return self

    def __enter__(self):
        cfg = tool_limits(self.settings.car)
        self.car = CarLink(cfg, CarVideo(cfg["video_url"], open_capture=self.open_capture), space=self.space)
        self.screen = Screen(self.car, self.window("Car tools"))
        return self.screen

    def __exit__(self, *error):
        self.car.close()
        self.screen.window.close()


TOOLS = {"check": check, "circles": circles, "delay": delay, "lowest": lowest}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("tool", choices=["check", "record", "lowest", "circles", "delay"])
    parser.add_argument("--seconds", type=float, default=30, help="only for record")
    parser.add_argument("--fake", action="store_true", help="rehearsal without a car")
    args = parser.parse_args()
    if args.tool == "delay":
        print("The delay test is not ready yet. Nothing was sent to the car.")
        return 1

    root, more = HERE, {}
    if args.fake:
        from fake_car import FakeWorld, WorldStream
        root = HERE / "output" / "fake_settings"
        (root / "simulation").mkdir(parents=True, exist_ok=True)
        for name in ("car_config.json", "config.json", "simulation/config.toml"):
            shutil.copyfile(HERE / name, root / name)
        world = FakeWorld()
        stream = WorldStream(world)
        save_json(root / "car_config.json", {"car_ip": "127.0.0.1", "control_port": world.car.port,
                                             "video_url": stream.url})
        world.car.show = True
        print("REHEARSAL: no real car, and the real settings do not change.")
        if args.tool == "delay":
            more["look_at_screen"] = lambda value: setattr(world, "screen", value)
    settings = Settings(root)
    folder = root / "output"
    folder.mkdir(exist_ok=True)
    try:
        if args.tool == "record":
            good = record(settings, Window("Record"), folder, args.seconds)
        else:
            good = TOOLS[args.tool](settings, Connection(settings), folder, **more)
    except Quit:
        print("You pressed Esc. The car is stopped. Only results that you confirmed were saved.")
        good = False
    print("Finished." if good else "Not finished.")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
