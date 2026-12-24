"""Measures the video delay by itself, and compares ways to receive the video.

  python video_delay.py

Put the car 10-15 cm in front of the window, looking at it. The window turns black
and white, and we measure how long it takes until the car's video shows it.
Only video is received. No command is sent, so the car cannot move.
"""
import os
import statistics
import threading
from time import perf_counter

import cv2
import numpy as np

from car_link import load_car_config

FLASHES = 14
LOW = "fflags;nobuffer|flags;low_delay|max_delay;0"
MODES = {           # name: (ffmpeg options, decoder threads)
    "1. as now": (None, None),
    "2. one thread": (None, 1),
    "3. low delay": ("rtsp_transport;tcp|" + LOW, 1),
    "4. low delay, UDP": ("rtsp_transport;udp|" + LOW, 1),
}
TITLE = "Video delay"


def open_video(url, options, threads):
    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
    if options:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
    settings = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000]
    if threads:
        settings += [cv2.CAP_PROP_N_THREADS, threads]
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, settings)


class Reader:
    """Reads in its own thread and keeps (arrival time, brightness) of every frame."""

    def __init__(self, capture):
        self.capture, self.values, self.on = capture, [], True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while self.on:
            ok, image = self.capture.read()
            if not ok:
                break
            h, w = image.shape[:2]
            self.values.append((perf_counter(), float(image[h // 4:h * 3 // 4:8, w // 4:w * 3 // 4:8].mean())))

    def close(self):
        self.on = False
        self.thread.join(4)
        self.capture.release()


class Stop(Exception):
    pass


def show(value, text, seconds):
    picture = np.full((600, 900, 3), value, np.uint8)
    cv2.putText(picture, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1, cv2.LINE_AA)
    cv2.imshow(TITLE, picture)
    key = cv2.waitKey(1)
    began = perf_counter()
    while perf_counter() - began < seconds:
        if key == 27:
            raise Stop
        key = cv2.waitKey(5)
    return began


def measure(reader, name):
    """Returns the delays in ms, or None if the car does not see the window."""
    text = name + "   Keep the car still.   Esc = quit"
    levels = []
    for value in (255, 0):
        show(value, text, 1.5)
        levels.append(statistics.median([v for _, v in reader.values[-8:]] or [0]))
    if levels[0] - levels[1] < 15:
        return None
    middle, delays, rng = sum(levels) / 2, [], np.random.default_rng()
    for i in range(FLASHES):
        white = i % 2 == 0
        began = show(255 if white else 0, text, 1.0 + 0.2 * rng.random())
        seen = [t - began for t, v in list(reader.values) if t > began and (v > middle) == white]
        if seen:
            delays.append(1000 * seen[0])
    return delays


def main():
    url = load_car_config()["video_url"]
    cv2.namedWindow(TITLE)
    cv2.setWindowProperty(TITLE, cv2.WND_PROP_TOPMOST, 1)
    rows = []
    try:
        for name, (options, threads) in MODES.items():
            show(128, "Opening the video: " + name, 0.1)
            capture = open_video(url, options, threads)
            if not capture.isOpened():
                rows.append(f"{name:20} no video")
                continue
            reader = Reader(capture)
            try:
                show(128, "Wait...", 1.5)
                began, count = perf_counter(), len(reader.values)
                delays = measure(reader, name)
                fps = (len(reader.values) - count) / (perf_counter() - began)
            finally:
                reader.close()
            if not delays:
                rows.append(f"{name:20} the car did not see the window. Move it closer.")
            else:
                rows.append(f"{name:20} {statistics.median(delays):4.0f} ms   "
                            f"(from {min(delays):.0f} to {max(delays):.0f}, {len(delays)} flashes, {fps:.0f} FPS)")
            print(rows[-1])
            show(128, "Next...", 1)
    except Stop:
        print("Stopped")
    cv2.destroyAllWindows()
    print("\n=== VIDEO DELAY ===", *rows, sep="\n")


if __name__ == "__main__":
    main()
