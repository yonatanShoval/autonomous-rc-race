"""The connection to the real car: live video in, Wheel % and Speed % out.

  python car_link.py        keyboard mode, for the first test with a car

In a program:

  with CarLink(load_car_config()) as car:
      car.start()                                  # nothing moves before this
      for number, time, image in car.video:        # same interface as VideoFile
          ...
          car.drive(command.wheel, command.speed)  # must be called all the time

A separate thread sends 20 packets per second, and with `send_at_once` also every
new command as soon as it is ready. It sends STOP instead of the
command whenever something is wrong, even if the main program is stuck:
  - stop() was called, or Space was pressed (in any window). Needs start() again.
  - no new video frame for `stop_after_s`. Continues when video and drive() return,
    or needs start() again if `continue_when_video_returns` is false.
  - drive() was not called for `stop_after_s`. Continues with the next drive().
When the program ends for any reason it sends STOP 10 more times.
"""
import argparse
import ctypes
import json
import math
import os
import socket
import sys
import threading
from collections import deque
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

HERE = Path(__file__).parent

# The packet of the lecturer's code (docs/lecturer_car_control.py)
BASE_PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING, THROTTLE, CHECKSUM = 9, 10, 14    # positions in the packet
THROTTLE_STOP = 128
SEND_EVERY_S = 0.05                         # 20 packets per second
LAST_STOPS = 10                             # STOP packets when the program ends


def load_car_config(path=HERE / "car_config.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- Wheel % and Speed % -> packet ----------

def build_packet(steering, throttle):
    packet = bytearray(BASE_PACKET)
    packet[STEERING], packet[THROTTLE] = steering, throttle
    packet[CHECKSUM] = packet[9] ^ packet[10] ^ packet[11]
    return bytes(packet)


def steering_byte(wheel, cfg):
    """0 = full left, 50 = straight, 100 = full right. Each side has its own limit."""
    if not math.isfinite(wheel):
        raise ValueError(f"Wheel is not a number: {wheel}")
    turn = min(max(wheel, 0), 100) / 50 - 1         # -1 .. 1
    center = cfg["steering_center"]
    limit = cfg["steering_full_right" if turn > 0 else "steering_full_left"]
    return round(center + abs(turn) * (limit - center))


def throttle_byte(speed, cfg):
    """0 = stop. Just above 0 = the lowest value that moves the car, 100 = throttle_full."""
    if not math.isfinite(speed):
        raise ValueError(f"Speed is not a number: {speed}")
    if speed < 0 and cfg.get("reverse_max_percent", 0) > 0:     # race.py allows this for recovery only
        lowest, full = cfg["throttle_reverse_lowest"], cfg["throttle_reverse_full"]
        return round(lowest + min(-speed, cfg["reverse_max_percent"]) / 100 * (full - lowest))
    speed = min(speed, cfg["max_speed_percent"])
    if speed <= 0:
        return THROTTLE_STOP
    lowest, full = cfg["throttle_lowest_moving"], cfg["throttle_full"]
    return round(lowest + speed / 100 * (full - lowest))


def check_config(cfg):
    names = ("steering_center", "steering_full_left", "steering_full_right",
             "throttle_lowest_moving", "throttle_full")
    for name in names:
        if type(cfg[name]) is not int or not 0 <= cfg[name] <= 255:
            raise ValueError(f"car_config.json: {name} must be a whole number from 0 to 255")
    left, center, right = (cfg[f"steering_{n}"] for n in ("full_left", "center", "full_right"))
    if not (left < center < right or left > center > right):
        raise ValueError("car_config.json: steering_center must be between full_left and full_right")
    lowest, full = (cfg[n] - THROTTLE_STOP for n in ("throttle_lowest_moving", "throttle_full"))
    if lowest * full <= 0 or abs(lowest) > abs(full):
        raise ValueError("car_config.json: throttle_lowest_moving must be between 128 (stop) "
                         "and throttle_full, and not 128 itself")
    if cfg.get("reverse_max_percent", 0) > 0:
        back = [cfg[n] - THROTTLE_STOP for n in ("throttle_reverse_lowest", "throttle_reverse_full")]
        if back[0] * lowest >= 0 or back[1] * lowest >= 0 or abs(back[0]) > abs(back[1]) or abs(back[1]) > 127:
            raise ValueError("car_config.json: throttle_reverse_lowest and _full must be on the other side "
                             "of 128 (stop) than throttle_lowest_moving")
    if not 0 <= cfg["max_speed_percent"] <= 100:
        raise ValueError("car_config.json: max_speed_percent must be from 0 to 100")
    if not 0 < cfg["stop_after_s"] <= 1:
        raise ValueError("car_config.json: stop_after_s must be above 0 and up to 1")
    if cfg.get("video_mode", "normal") not in VIDEO_MODES:
        raise ValueError(f"car_config.json: video_mode must be one of {', '.join(VIDEO_MODES)}")
    if type(cfg["continue_when_video_returns"]) is not bool:
        raise ValueError("car_config.json: continue_when_video_returns must be true or false")


# ---------- Video ----------

LOW_DELAY = "fflags;nobuffer|flags;low_delay|max_delay;0"
VIDEO_MODES = {         # name: (ffmpeg options, decoder threads). Compare them with video_delay.py
    "normal": (None, None),
    "one_thread": (None, 1),            # several threads each hold back one frame
    "low_delay": ("rtsp_transport;tcp|" + LOW_DELAY, 1),
    "low_delay_udp": ("rtsp_transport;udp|" + LOW_DELAY, 1),
}


def open_stream(url, mode="normal"):
    options, threads = VIDEO_MODES[mode]
    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
    if options:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
    # Without these limits a lost connection can block for 30 seconds
    settings = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000]
    if threads:
        settings += [cv2.CAP_PROP_N_THREADS, threads]
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, settings)


def stream_opener(cfg):
    """open_stream with the video_mode of car_config.json."""
    return lambda url: open_stream(url, cfg.get("video_mode", "normal"))


class CarVideo:
    """Reads the stream in its own thread and keeps only the newest frame.
    Reconnects by itself. A jump in the frame number means frames were skipped."""

    def __init__(self, url, width=None, height=None, open_capture=open_stream):
        self.url, self.size, self._open = url, (width, height), open_capture
        self._new = threading.Condition()
        self._frame = None                  # (number, time, image)
        self._count = self._given = 0       # frames received / number after the last one given
        self._arrivals = deque(maxlen=50)
        self._began = perf_counter()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="car video", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._closing.is_set():
            capture = None
            try:
                capture = self._open(self.url)
                while not self._closing.is_set():
                    ok, image = capture.read()
                    if not ok:
                        break
                    self._keep(image)
            except Exception as error:      # e.g. a damaged stream: report, then reconnect
                print(f"Video error: {error}", file=sys.stderr)
            finally:
                if capture is not None:
                    capture.release()
            self._closing.wait(0.3)

    def _keep(self, image):
        now = perf_counter()
        with self._new:
            self._frame = (self._count, now - self._began, image)
            self._count += 1
            self._arrivals.append(now)
            self._new.notify_all()

    def age(self):
        """Seconds since the last frame arrived. Infinite before the first one."""
        with self._new:
            return perf_counter() - self._arrivals[-1] if self._arrivals else math.inf

    @property
    def fps(self):
        """Measured: how many frames arrive per second."""
        with self._new:
            if len(self._arrivals) < 2:
                return 0.0
            return (len(self._arrivals) - 1) / max(self._arrivals[-1] - self._arrivals[0], 1e-6)

    def read(self, timeout=0.1):
        """The newest frame that was not given yet, or None if there is no new one."""
        with self._new:
            if not self._new.wait_for(lambda: self._count > self._given, timeout):
                return None
            number, time, image = self._frame
            self._given = number + 1
        if self.size[0] and (image.shape[1], image.shape[0]) != self.size:
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        return number, time, image

    def __iter__(self):
        """Waits while the video is lost. To handle keys meanwhile, use read()."""
        while not self._closing.is_set():
            frame = self.read()
            if frame is not None:
                yield frame

    def close(self):
        self._closing.set()
        self._thread.join(timeout=1)


# ---------- Control ----------

def space_pressed():
    """True if Space is down, or was pressed since the last call. Works in any window."""
    if sys.platform != "win32":
        return False
    return ctypes.windll.user32.GetAsyncKeyState(0x20) != 0


class CarLink:
    def __init__(self, cfg, video=None, width=None, height=None, space=space_pressed):
        check_config(cfg)
        self.cfg = cfg
        self._address = (cfg["car_ip"], cfg["control_port"])
        self._space = space
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._stopped = "not started"       # why we are stopped until start(), or None
        self._command = None                # (steering byte, throttle byte)
        self._command_time = -math.inf
        self.status = "not started"         # "driving", or why STOP is being sent
        self.sent = (cfg["steering_center"], THROTTLE_STOP)     # last bytes sent
        self.network_error = None
        self._wake, self._closing = threading.Event(), threading.Event()
        self.video = video or CarVideo(cfg["video_url"], width, height, stream_opener(cfg))
        # Not a daemon: Python waits for this thread, so the last STOPs are always sent
        self._thread = threading.Thread(target=self._run, name="car control")
        self._thread.start()
        _stop_when_window_closes(self)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def start(self):
        """Allow driving. Needed once at the beginning and after every stop()."""
        self._space()                       # forget an old key press
        with self._lock:
            self._stopped, self._command = None, None

    def stop(self, reason="stop"):
        """Stop now, and stay stopped until start()."""
        with self._lock:
            self._stopped, self._command = reason, None
        self._wake.set()

    def drive(self, wheel, speed):
        """Set the command. It is repeated 20 times per second, for `stop_after_s` at most."""
        if not self._thread.is_alive():
            raise RuntimeError("The car connection is closed")
        command = steering_byte(wheel, self.cfg), throttle_byte(speed, self.cfg)
        with self._lock:
            self._command, self._command_time = command, perf_counter()
        if self.cfg.get("send_at_once", False):
            self._wake.set()

    def close(self):
        """Send the last STOP packets, then close the video. Safe to call twice."""
        self._closing.set()
        self._wake.set()
        self._thread.join(timeout=3)
        self.video.close()

    def _why_stop(self):
        """The reason to send STOP now, or None. Called with the lock."""
        if self._space():
            self._stopped = "Space"
        if self._stopped:
            return self._stopped
        if self.video.age() > self.cfg["stop_after_s"]:
            if not self.cfg["continue_when_video_returns"]:
                self._stopped = "video lost"
            return "video lost"
        if self._command is None or perf_counter() - self._command_time > self.cfg["stop_after_s"]:
            return "no command"
        return None

    def _run(self):
        try:
            next_time = perf_counter()
            while not self._closing.is_set() and threading.main_thread().is_alive():
                with self._lock:
                    reason = self._why_stop()
                    if reason:
                        self._command = None    # an old command must never come back
                    self.status = reason or "driving"
                    self._send(*(self._command or (self.cfg["steering_center"], THROTTLE_STOP)))
                # A new command or stop() ends the waiting early
                next_time = max(next_time + SEND_EVERY_S, perf_counter())
                if self._wake.wait(max(next_time - perf_counter(), 0)):
                    next_time = perf_counter()
                self._wake.clear()
        finally:
            self.status = "closed"
            for _ in range(LAST_STOPS):
                self._send(self.cfg["steering_center"], THROTTLE_STOP)
                sleep(SEND_EVERY_S)
            self._socket.close()

    def _send(self, steering, throttle):
        try:
            self._socket.sendto(build_packet(steering, throttle), self._address)
            self.sent, self.network_error = (steering, throttle), None
        except OSError as error:            # e.g. WiFi is off: keep trying
            self.network_error = str(error)


_links, _console_handler = [], None


def _stop_when_window_closes(link):
    """Closing the terminal window kills Python without running `finally`.
    Windows calls this handler first, and we use it to send the last STOPs."""
    global _console_handler
    _links.append(link)
    if sys.platform != "win32" or _console_handler:
        return

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
    def handler(event):
        if event != 0:                      # 0 is Ctrl+C, which Python handles well
            for each in _links:
                each.close()
        return 0
    _console_handler = handler              # must stay in memory
    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, 1)


# ---------- Keyboard mode ----------

ENTER, SPACE, ESC = 13, 32, 27
LEFT, UP, RIGHT, DOWN = 0x250000, 0x260000, 0x270000, 0x280000      # Windows codes
WINDOW = "Car keyboard mode"
HELP = ("Enter = allow driving    SPACE = STOP    Esc = quit",
        "Up/Down = speed    Left/Right = wheel    0 = straight    1/2 = trim left/right")


def draw_screen(image, car, wheel, speed):
    height, width = image.shape[:2]
    screen = np.zeros((height + 150, width, 3), np.uint8)
    screen[:height] = image
    color = (0, 255, 0) if car.status == "driving" else (0, 0, 255)
    rows = [(f"{car.status.upper()}   {car.network_error or ''}", color),
            (f"Wheel {wheel}%  Speed {speed}%   sent bytes: steering {car.sent[0]}, "
             f"throttle {car.sent[1]}   trim {car.cfg['steering_center']}", (255, 255, 255)),
            (HELP[0], (180, 180, 180)), (HELP[1], (180, 180, 180))]
    for i, (text, row_color) in enumerate(rows):
        cv2.putText(screen, text, (10, height + 28 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, row_color, 1,
                    cv2.LINE_AA)
    # A clock for measuring the video delay: point the car at this screen
    cv2.putText(screen, f"{perf_counter() % 100:05.2f}", (width - 190, height + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(screen, f"{car.video.fps:.0f} FPS", (width - 100, height + 96),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return screen


def keyboard_mode(cfg, size):
    print(*HELP, sep="\n")
    print("Click the video window first. Space stops the car from any window.")
    step = cfg["keyboard_speed_step"]
    wheel, speed = 50, 0
    image = np.zeros((size[1], size[0], 3), np.uint8)
    with CarLink(cfg, width=size[0], height=size[1]) as car:
        cv2.namedWindow(WINDOW)
        while True:
            frame = car.video.read(timeout=0.02)
            if frame is not None:
                image = frame[2]
            elif car.video.age() > cfg["stop_after_s"]:
                image = image // 2          # goes dark when the video is lost
            if car.status != "driving":
                speed = 0                   # after any stop, begin from zero again
            cv2.imshow(WINDOW, draw_screen(image, car, wheel, speed))
            key = cv2.waitKeyEx(1)
            if key == ESC or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == SPACE:
                car.stop("Space")
                speed = 0
            elif key == ENTER:
                car.start()
                wheel, speed = 50, 0
            elif key == UP:
                speed = min(speed + step, cfg["max_speed_percent"])
            elif key == DOWN:
                speed = max(speed - step, 0)
            elif key in (LEFT, RIGHT):
                wheel = min(max(wheel + (10 if key == RIGHT else -10), 0), 100)
            elif key == ord("0"):
                wheel = 50
            elif key in (ord("1"), ord("2")):
                to_right = 1 if cfg["steering_full_right"] > cfg["steering_full_left"] else -1
                trim = cfg["steering_center"] + (to_right if key == ord("2") else -to_right)
                low, high = sorted((cfg["steering_full_left"], cfg["steering_full_right"]))
                if low < trim < high:
                    cfg["steering_center"] = trim
            car.drive(wheel, speed)
    cv2.destroyAllWindows()
    print(f"Car stopped. To keep the trim, write in car_config.json: "
          f"\"steering_center\": {cfg['steering_center']}")


def frame_size():
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    return config["frame_width"], config["frame_height"]


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawTextHelpFormatter).parse_args()
    keyboard_mode(load_car_config(), frame_size())
