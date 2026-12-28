"""Link to the RC car: UDP drive packets + RTSP camera.

Packet layout and addresses come from the course starting point:
https://github.com/naomital/my-car-control
"""
import os
import socket
import threading
import time

import cv2

import finder
from brain import H, W

FFMPEG_ENV = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
CENTER = 0x80                     # 128: straight wheels / motor off
STEER_RANGE = 0x40                # full lock is 128 +- 64
MAX_THROTTLE = 0x96               # safety ceiling (150)
BASE_PACKET = bytes.fromhex("ca47d5000000000066808080000080 99".replace(" ", ""))


def build_packet(steering: int, throttle: int) -> bytes:
    """16-byte drive packet: [9]=steering, [10]=throttle, [14]=XOR of 9..11."""
    p = bytearray(BASE_PACKET)
    p[9] = max(0, min(255, int(steering)))
    p[10] = max(0, min(255, int(throttle)))
    p[14] = p[9] ^ p[10] ^ p[11]
    return bytes(p)


def steer_to_byte(steer: float, flip: bool = False) -> int:
    """steer in [-1, 1], +1 = full LEFT. On this car a smaller byte is left."""
    steer = max(-1.0, min(1.0, steer))
    if flip:
        steer = -steer
    return int(round(CENTER - steer * STEER_RANGE))


class CarLink:
    """Sends the current command 20 times a second and keeps the newest frame."""

    def __init__(self, port: int = 23458):
        self.addr = (finder.DEFAULT_IP, int(port))
        self.url = f"rtsp://{finder.DEFAULT_IP}{finder.RTSP_PATHS[0]}"
        self.command = (CENTER, CENTER)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._frame = None
        self._count = 0
        self._stamp = 0.0
        self._alive = True
        self.video_error = ""
        self.send_error = ""
        for target in (self._send_loop, self._video_loop):
            threading.Thread(target=target, daemon=True).start()

    def _send(self):
        try:
            self._sock.sendto(build_packet(*self.command), self.addr)
            self.send_error = ""
        except OSError as exc:
            self.send_error = f"cannot send to car: {exc}"

    def _send_loop(self):
        while self._alive:
            self._send()
            time.sleep(0.05)

    def _open(self, mode):
        """mode None = exactly OpenCV's defaults, as in the course starter code."""
        if mode is None:
            os.environ.pop(FFMPEG_ENV, None)
        else:
            os.environ[FFMPEG_ENV] = f"rtsp_transport;{mode}"
        limits = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            limits = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 7000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, limits)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _progress(self, text):
        # once it has failed, keep that message on screen while retrying
        if not self.video_error.startswith("No video"):
            self.video_error = text

    def _video_loop(self):
        while self._alive:
            self._progress("looking for the car...")
            found = finder.find_car()
            if found:
                ip, self.url = found
                self.addr = (ip, self.addr[1])
            notes = [f"search result: {found}"]
            got_video = False
            for mode in (None, "udp", "tcp"):
                if not self._alive:
                    return
                self._progress(f"opening the camera ({mode or 'default'})...")
                cap = self._open(mode)
                opened = cap.isOpened()
                frames = 0
                while self._alive and opened:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self._frame, self._stamp = frame, time.time()
                    self._count += 1
                    frames += 1
                    self.video_error = ""
                cap.release()
                notes.append(f"{self.url} mode={mode or 'default'}: opened={opened} frames={frames}")
                if frames:
                    got_video = True
                    break
            if self._alive and not got_video:
                finder.write_report(notes)
                self.video_error = ("No video. Check the laptop is on the CAR's Wi-Fi and the car's "
                                    "phone app is closed. Send report.txt (in the ex4_web folder).")
                time.sleep(3.0)
            elif self._alive:
                self.video_error = "video lost, reconnecting"

    def latest(self):
        """(frame or None, frame number, age in seconds)."""
        age = time.time() - self._stamp if self._frame is not None else 1e9
        return self._frame, self._count, age

    def close(self):
        self.command = (CENTER, CENTER)
        for _ in range(8):            # UDP may drop, so repeat the stop
            self._send()
            time.sleep(0.03)
        self._alive = False


class MockCarLink(CarLink):
    """CarLink that does NOT send UDP packets — for MOCK mode testing.

    Same interface as CarLink: latest() returns (frame, count, age),
    command property accepts (steer_byte, throttle_byte).
    But _send() is a no-op, so no physical actuation occurs.
    Camera/video loop is also disabled — no RTSP connection attempted.
    """

    def __init__(self, port: int = 23458):
        # Don't call CarLink.__init__ (it starts threads and opens sockets)
        self.addr = ("0.0.0.0", int(port))
        self.url = ""
        self.command = (CENTER, CENTER)
        self._sock = None
        self._frame = None
        self._count = 0
        self._stamp = 0.0
        self._alive = True
        self.video_error = "MOCK mode - no camera"
        self.send_error = ""

    def _send(self):
        # No-op: MOCK mode does not send UDP packets
        self.send_error = ""

    def _send_loop(self):
        # No-op: no background sending in MOCK
        while self._alive:
            time.sleep(0.05)

    def _open(self, mode):
        # No-op: no video capture in MOCK
        class FakeCap:
            def isOpened(self): return False
            def read(self): return False, None
            def release(self): pass
            def set(self, *a, **k): pass
        return FakeCap()

    def _video_loop(self):
        # No-op: no camera in MOCK mode
        while self._alive:
            time.sleep(1.0)

    def latest(self):
        """Return a synthetic blank frame for MOCK mode (no camera)."""
        import numpy as np
        import cv2
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:] = (40, 40, 50)
        cv2.putText(frame, "MOCK MODE - NO CAMERA", (W // 2 - 150, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 255), 2)
        self._count += 1
        self._stamp = time.time()
        return frame, self._count, 0.0

    def close(self):
        self.command = (CENTER, CENTER)
        self._alive = False
