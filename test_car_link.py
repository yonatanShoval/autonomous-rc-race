"""Checks car_link.py without a car.

  python -m unittest test_car_link            all tests, about 30 seconds
  python test_car_link.py demo [video.mp4]    keyboard mode with a fake car

The fake car receives the real UDP packets on this computer, and checks them.
"""
import ctypes
import importlib.util
import json
import math
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import car_link
from car_link import CarLink, CarVideo, build_packet, check_config, load_car_config, steering_byte, throttle_byte

HERE = Path(__file__).parent
CFG = {"car_ip": "127.0.0.1", "control_port": 0, "video_url": "fake",
       "steering_full_left": 70, "steering_center": 130, "steering_full_right": 180,
       "throttle_lowest_moving": 132, "throttle_full": 142, "max_speed_percent": 80,
       "stop_after_s": 0.5, "continue_when_video_returns": True, "keyboard_speed_step": 10}
STOP = (130, 128)       # centered steering, motor off


class FakeCar:
    """Receives packets like the car: a packet with a wrong checksum is refused."""

    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", 0))
        self.port = self.socket.getsockname()[1]
        self.packets, self.refused = [], 0          # packets: (time, steering, throttle)
        self.show = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = None
        while True:
            try:
                data = self.socket.recv(100)
            except OSError:
                return
            good = (len(data) == 16 and data[:9].hex() == "ca47d5000000000066"
                    and data[14] == data[9] ^ data[10] ^ data[11] and data[15] == 0x99)
            if not good:
                self.refused += 1
                continue
            self.packets.append((time.perf_counter(), data[9], data[10]))
            if self.show and data[9:11] != last:
                last = data[9:11]
                print(f"fake car received: steering {data[9]}, throttle {data[10]}")

    def since(self, start):
        return [p[1:] for p in list(self.packets) if p[0] >= start]

    def close(self):
        self.socket.close()


class FakeCamera:
    """Replaces cv2.VideoCapture. Frame n is filled with the value n % 256."""

    def __init__(self, fps=50):
        self.wait, self.on, self.count, self.opened = 1 / fps, True, 0, 0

    def open(self, url):
        self.opened += 1
        return self

    def read(self):
        time.sleep(self.wait)
        if not self.on:
            return False, None
        self.count += 1
        return True, np.full((48, 84, 3), (self.count - 1) % 256, np.uint8)

    def release(self):
        pass


class BytesTest(unittest.TestCase):
    def test_wheel(self):
        for wheel, expected in ((50, 130), (0, 70), (100, 180), (25, 100), (75, 155), (-20, 70), (130, 180)):
            self.assertEqual(steering_byte(wheel, CFG), expected, wheel)

    def test_wheel_when_the_car_steers_the_other_way(self):
        cfg = {**CFG, "steering_full_left": 190, "steering_full_right": 60}
        check_config(cfg)
        self.assertEqual([steering_byte(w, cfg) for w in (0, 50, 100)], [190, 130, 60])

    def test_speed(self):
        for speed, expected in ((0, 128), (-5, 128), (1, 132), (50, 137), (80, 140), (100, 140)):
            self.assertEqual(throttle_byte(speed, CFG), expected, speed)

    def test_never_backward(self):
        for speed in range(-100, 200):
            self.assertGreaterEqual(throttle_byte(speed, CFG), 128)

    def test_not_a_number(self):
        for bad in (math.nan, math.inf):
            self.assertRaises(ValueError, steering_byte, bad, CFG)
            self.assertRaises(ValueError, throttle_byte, bad, CFG)

    def test_packet_and_checksum(self):
        self.assertEqual(build_packet(128, 128).hex(" "), "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
        # 0xC0 ^ 0x8A ^ 0x80 = 0xCA
        self.assertEqual(build_packet(0xC0, 0x8A).hex(" "), "ca 47 d5 00 00 00 00 00 66 c0 8a 80 00 00 ca 99")

    def test_same_packets_as_the_lecturer(self):
        path = HERE / "docs" / "lecturer_car_control.py"
        if not path.exists():
            self.skipTest("the lecturer's file is not in git")
        spec = importlib.util.spec_from_file_location("lecturer", path)
        lecturer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lecturer)
        for steering in range(256):
            for throttle in range(256):
                self.assertEqual(build_packet(steering, throttle), bytes(lecturer.build_packet(steering, throttle)))

    def test_config(self):
        check_config(CFG)
        check_config(load_car_config())
        for wrong in ({"steering_center": 60}, {"steering_full_right": 300}, {"throttle_full": 120},
                      {"throttle_lowest_moving": 128}, {"max_speed_percent": 150}, {"stop_after_s": 5},
                      {"continue_when_video_returns": "no"}):
            self.assertRaises(ValueError, check_config, {**CFG, **wrong})


class VideoTest(unittest.TestCase):
    def test_only_the_newest_frame(self):
        camera = FakeCamera(fps=100)
        video = CarVideo("fake", 42, 24, camera.open)
        self.addCleanup(video.close)
        numbers = []
        for number, seconds, image in video:
            self.assertEqual(image.shape, (24, 42, 3))
            self.assertEqual(image[0, 0, 0], number % 256)
            self.assertLessEqual(camera.count - number, 3)      # not an old frame
            numbers.append(number)
            time.sleep(0.1)                                     # a slow program
            if len(numbers) == 5:
                break
        self.assertGreater(numbers[-1] - numbers[0], 15)        # frames were skipped

    def test_lost_and_back(self):
        camera = FakeCamera()
        video = CarVideo("fake", open_capture=camera.open)
        self.addCleanup(video.close)
        self.assertIsNotNone(video.read(1))
        camera.on = False
        time.sleep(0.6)
        video.read(0)
        self.assertIsNone(video.read(0.05))
        self.assertGreater(video.age(), 0.5)
        camera.on = True
        self.assertIsNotNone(video.read(2))
        self.assertGreater(camera.opened, 1)


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.fake, self.camera, self.space = FakeCar(), FakeCamera(), False
        video = CarVideo("fake", open_capture=self.camera.open)
        self.car = CarLink({**CFG, "control_port": self.fake.port}, video, space=lambda: self.space)
        self.addCleanup(self.fake.close)
        self.addCleanup(self.car.close)
        video.read(1)

    def drive(self, seconds, wheel=100, speed=50):
        """Like the main program: a new command for every frame."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.car.drive(wheel, speed)
            time.sleep(0.02)

    def start(self):
        self.car.start()
        self.drive(0.3)
        self.assertEqual(self.fake.packets[-1][1:], (180, 137))
        self.assertEqual(self.car.status, "driving")

    def assert_stopped_since(self, start, at_least=5):
        packets = self.fake.since(start)
        self.assertGreaterEqual(len(packets), at_least)
        self.assertEqual(set(packets), {STOP})

    def last_moving(self):
        return max(p[0] for p in self.fake.packets if p[1:] != STOP)

    def test_does_not_move_before_start(self):
        self.drive(0.4)
        self.assert_stopped_since(0)

    def test_20_packets_per_second(self):
        self.start()
        begin = time.perf_counter()
        self.drive(2)
        self.assertAlmostEqual(len(self.fake.since(begin)), 40, delta=3)
        self.assertEqual(self.fake.refused, 0)

    def test_video_lost(self):
        self.start()
        self.camera.on = False
        lost = time.perf_counter()
        self.drive(1.2)                     # the program still wants to drive
        self.assertAlmostEqual(self.last_moving() - lost, 0.5, delta=0.12)
        self.assert_stopped_since(lost + 0.65)
        self.assertEqual(self.car.status, "video lost")
        # Video is back: the old command must not come back, only a new one
        self.camera.on = True
        back = time.perf_counter()
        time.sleep(0.8)
        self.assert_stopped_since(back)
        self.drive(0.2)
        self.assertEqual(self.car.status, "driving")

    def test_video_lost_and_must_not_continue(self):
        self.car.cfg["continue_when_video_returns"] = False
        self.start()
        self.camera.on = False
        lost = time.perf_counter()
        self.drive(0.8)
        self.camera.on = True
        self.drive(0.8)                     # video and commands are back
        self.assertLess(self.car.video.age(), 0.5)
        self.assert_stopped_since(lost + 0.65)
        self.assertEqual(self.car.status, "video lost")
        self.start()                        # only start() lets it drive again

    def test_program_is_stuck(self):
        self.start()
        stuck = time.perf_counter()
        time.sleep(1)
        self.assertAlmostEqual(self.last_moving() - stuck, 0.5, delta=0.12)
        self.assert_stopped_since(stuck + 0.65)

    def test_space(self):
        self.start()
        self.space = True
        pressed = time.perf_counter()
        time.sleep(0.1)
        self.space = False
        self.drive(0.8)                     # released, but it stays stopped
        self.assertLess(self.last_moving() - pressed, 0.08)
        self.assert_stopped_since(pressed + 0.1, 10)
        self.assertEqual(self.car.status, "Space")
        self.start()

    def test_stop_call(self):
        self.start()
        self.car.stop()
        called = time.perf_counter()
        self.drive(0.5)
        self.assertLess(self.last_moving() - called, 0.03)
        self.assert_stopped_since(called + 0.03)

    def test_close(self):
        self.start()
        called = time.perf_counter()
        self.car.close()
        self.car.close()                    # twice is fine
        time.sleep(0.05)
        self.assert_stopped_since(called + 0.03, 9)
        self.assertRaises(RuntimeError, self.car.drive, 50, 50)

    def test_error_in_the_program(self):
        self.start()
        with self.assertRaises(ZeroDivisionError):
            with self.car:
                failed = time.perf_counter()
                1 / 0
        time.sleep(0.05)
        self.assert_stopped_since(failed + 0.03, 9)

    def test_bad_command_is_an_error(self):
        self.start()
        self.assertRaises(ValueError, self.car.drive, math.nan, 50)

    def test_network_error_does_not_end_the_thread(self):
        self.start()
        # The system refuses broadcast without permission, so nothing is sent
        self.car._address = ("255.255.255.255", self.fake.port)
        self.drive(0.2)
        self.assertIsNotNone(self.car.network_error)
        self.car._address = ("127.0.0.1", self.fake.port)
        self.start()
        self.assertIsNone(self.car.network_error)


# A separate program that drives, and then ends in a bad way
CHILD = """
import ctypes, sys, threading, time
import car_link, test_car_link as t
camera = t.FakeCamera()
video = car_link.CarVideo("fake", open_capture=camera.open)
car = car_link.CarLink({**t.CFG, "control_port": int(sys.argv[1])}, video, space=lambda: False)
video.read(1)
car.start()
print(ctypes.windll.kernel32.GetConsoleWindow() if sys.platform == "win32" else 0, flush=True)
end = time.time() + (0.5 if sys.argv[2] == "error" else 20)
while time.time() < end:
    car.drive(100, 50)
    time.sleep(0.02)
raise SystemError("a test error, without close()")
"""


class ProgramEndsTest(unittest.TestCase):
    """Each test runs a real second program, which drives until something ends it."""

    def run_child(self, how, end_it, **options):
        fake = FakeCar()
        self.addCleanup(fake.close)
        child = subprocess.Popen([sys.executable, "-c", CHILD, str(fake.port), how], cwd=HERE, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
        self.addCleanup(child.kill)
        window = int(child.stdout.readline())
        time.sleep(0.4)
        end_it(child, window)
        child.communicate(timeout=10)
        time.sleep(0.05)
        packets = [p[1:] for p in fake.packets]
        self.assertIn((180, 137), packets)                  # it was really driving
        self.assertEqual(set(packets[-10:]), {STOP})        # and the last packets are STOP

    def test_error_without_close(self):
        self.run_child("error", lambda child, window: None)

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_ctrl_break(self):
        self.run_child("wait", lambda child, window: child.send_signal(signal.CTRL_BREAK_EVENT),
                       creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_terminal_window_closed(self):
        hidden = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=0)
        close_message = 0x0010
        self.run_child("wait", lambda child, window: self.assertTrue(
                           ctypes.windll.user32.PostMessageW(ctypes.c_void_p(window), close_message, 0, 0)),
                       creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=hidden)


# ---------- A video stream over the network, for the demo and one test ----------

class FakeStream:
    """Sends a video as MJPEG over HTTP. The real car uses RTSP, which is not tested here."""

    def __init__(self, video=None):
        self.on = True
        # Opened here and not in the server: OpenCV cannot open two videos at the same moment
        capture = cv2.VideoCapture(str(video)) if video else None
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for image in stream.images(capture):
                        while not stream.on:            # connected, but silent
                            time.sleep(0.05)
                        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                         % len(jpeg) + jpeg + b"\r\n")
                        time.sleep(0.04)
                except OSError:
                    pass                                # the program closed the video

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}/video.mjpg"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def images(capture):
        count = 0
        while True:
            ok, image = capture.read() if capture else (False, None)
            if not ok:
                if capture and count:                   # play again from the beginning
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    count = 0
                    continue
                image = np.full((478, 848, 3), 60, np.uint8)
                cv2.putText(image, f"fake video {count}", (200, 250), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,) * 3, 3)
            count += 1
            yield image

    def close(self):
        self.on = True
        self.server.shutdown()
        self.server.server_close()


class StreamTest(unittest.TestCase):
    def test_silent_stream(self):
        """The connection stays open but no frames arrive, as when the car is out of range."""
        fake, stream = FakeCar(), FakeStream()
        self.addCleanup(fake.close)
        self.addCleanup(stream.close)
        cfg = {**CFG, "control_port": fake.port, "video_url": stream.url}
        with CarLink(cfg, space=lambda: False) as car:
            self.assertIsNotNone(car.video.read(15), "no video")
            car.start()

            def drive(seconds):
                end = time.perf_counter() + seconds
                while time.perf_counter() < end:
                    car.drive(100, 50)
                    time.sleep(0.02)
            drive(0.5)
            self.assertEqual(car.status, "driving")
            stream.on = False
            lost = time.perf_counter()
            drive(1)
            self.assertEqual(car.status, "video lost")
            self.assertEqual(set(fake.since(lost + 0.7)), {STOP})
            stream.on = True
            self.assertTrue(self.wait_for_driving(car, drive))

    @staticmethod
    def wait_for_driving(car, drive):
        for _ in range(50):
            drive(0.2)
            if car.status == "driving":
                return True
        return False


def demo(video):
    fake, stream = FakeCar(), FakeStream(video)
    fake.show = True
    cfg = {**load_car_config(), "car_ip": "127.0.0.1", "control_port": fake.port, "video_url": stream.url}
    car_link.keyboard_mode(cfg, car_link.frame_size())


if __name__ == "__main__":
    if sys.argv[1:2] == ["demo"]:
        demo(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        unittest.main()
