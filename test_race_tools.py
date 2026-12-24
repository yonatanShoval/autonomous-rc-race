"""Checks race.py and car_tools.py with a fake car, without a window.

  python -m unittest test_race_tools          about 2 minutes
"""
import contextlib
import csv
import io
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock

import cv2

import car_tools
import race
from car_link import DOWN, ENTER, ESC, SPACE, UP, load_car_config
from fake_car import FakeWorld, WorldStream
from test_car_link import FakeCar, FakeStream

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
# A test car with its own values, so that tuning the real car does not break the tests
TEST_CAR = {"steering_full_left": 64, "steering_center": 128, "steering_full_right": 192,
            "throttle_lowest_moving": 129, "throttle_full": 138}
VIDEO = HERE / "videos" / "6.mp4"


class VideoCamera:
    """A recorded video at normal speed, instead of cv2.VideoCapture."""

    def __init__(self, path=VIDEO):
        self.file, self.on, self.next = cv2.VideoCapture(str(path)), True, time.perf_counter()

    def open(self, url):
        return self

    def read(self):
        self.next = max(self.next + 0.04, time.perf_counter() - 0.04)
        time.sleep(max(self.next - time.perf_counter(), 0))
        return self.file.read() if self.on else (False, None)

    def release(self):
        pass


class FakeWindow:
    """`hand(seconds since the start)` returns the key to press."""

    def __init__(self, hand):
        self.hand, self.began = hand, time.perf_counter()

    def show(self, image):
        assert image.dtype == "uint8"
        time.sleep(0.002)
        seconds = time.perf_counter() - self.began
        if seconds > 45:
            raise TimeoutError(f"the test is stuck, answers left: {getattr(self.hand, "left", "")}")
        return self.hand(seconds)

    def close(self):
        pass


def press(plan):
    """plan: [(second, key or function)]"""
    plan = list(plan)

    def hand(seconds):
        if plan and seconds >= plan[0][0]:
            action = plan.pop(0)[1]
            return (action() or -1) if callable(action) else action
        return -1
    return hand


def count_frames(path):
    file, count = cv2.VideoCapture(str(path)), 0
    while file.read()[0]:
        count += 1
    return count


def config_value(folder):
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))["track"]["road_width_cm"]


class WithFolder(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, True)
        quiet = contextlib.redirect_stdout(io.StringIO())
        self.printed = quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)


@unittest.skipUnless(VIDEO.exists(), "videos/6.mp4 is needed")
class RaceTest(WithFolder):
    def run_race(self, plan, max_speed=5, camera=None):
        car = FakeCar()
        self.addCleanup(car.close)
        cfg = {**load_car_config(), **TEST_CAR, "car_ip": "127.0.0.1", "control_port": car.port}
        self.camera, self.car = camera or VideoCamera(), car
        return race.race(cfg, CONFIG, max_speed, self.folder, "t", FakeWindow(press(plan)),
                         space=lambda: False, open_capture=self.camera.open)

    def check_files(self):
        rows = list(csv.reader(open(self.folder / "t.csv")))
        self.assertEqual(rows[0], ["time", "frame", "wheel", "speed"])
        numbers = [int(row[1]) for row in rows[1:]]
        self.assertEqual(numbers, list(range(len(numbers))))        # one row for every frame
        self.assertEqual(count_frames(self.folder / "t_original.avi"), len(numbers))
        self.assertEqual(count_frames(self.folder / "t_overlay.mp4"), len(numbers))
        return [(float(t), float(w), float(s)) for t, _, w, s in rows[1:]]

    def throttle(self, start, end):
        return {p[2] for p in self.car.packets if start <= p[0] < end}

    def test_start_stop_and_files(self):
        now = {}
        mark = lambda name: lambda: now.__setitem__(name, time.perf_counter())
        frames, sure, recorder = self.run_race([
            (0, ENTER),                     # too early: refused
            (5, mark("enter")), (5.05, ENTER), (8, mark("space")), (8.02, SPACE), (10, ESC)])
        self.assertEqual(self.throttle(0, now["enter"]), {128})
        self.assertIn(129, self.throttle(now["enter"], now["space"]))
        self.assertLessEqual(max(self.throttle(0, 1e12)), 129)      # 5% = the lowest value
        self.assertEqual(self.throttle(now["space"] + 0.2, 1e12), {128})
        rows = self.check_files()
        self.assertGreater(len(rows), 150)
        self.assertGreater(sure / frames, 0.7)
        self.assertEqual({s for t, _, s in rows if t < 4}, {0.0})
        self.assertEqual(max(s for _, _, s in rows), 5)
        self.assertEqual(rows[-1][2], 0)
        self.assertGreater(len({w for _, w, _ in rows}), 20)
        self.assertEqual(recorder.dropped, 0)

    def test_error_keeps_files_and_stops(self):
        def fail():
            raise ZeroDivisionError
        with self.assertRaises(ZeroDivisionError):
            self.run_race([(4, ENTER), (6, fail)], max_speed=100)
        self.assertIn(True, [p[2] > 129 for p in self.car.packets])
        self.assertEqual({p[2] for p in self.car.packets[-9:]}, {128})
        self.assertGreater(len(self.check_files()), 80)

    def test_video_lost_and_new_calibration(self):
        now = {}

        def lose():
            now["lost"], self.camera.on = time.perf_counter(), False

        def back():
            now["back"], self.camera.on = time.perf_counter(), True
        self.run_race([(4, ENTER), (6, lose), (8, back), (10, SPACE), (10.5, ord("0")), (13, ENTER), (15, ESC)])
        self.assertIn(129, self.throttle(now["lost"] - 1, now["lost"]))
        self.assertEqual(self.throttle(now["lost"] + 0.7, now["back"]), {128})
        self.assertIn(129, self.throttle(now["back"], now["back"] + 2))
        self.assertIn(129, self.throttle(now["back"] + 5, 1e12))    # after the new calibration
        self.check_files()

    def test_cannot_calibrate(self):
        """A gray floor first, then the track: a message, and then it works by itself."""
        camera, texts = VideoCamera(), []
        real_read, real_write, on_track = camera.read, race.write, []

        def read():
            good, image = real_read()
            return good, image if on_track else image * 0 + 90
        camera.read = read

        def write(image, text, *rest):
            texts.append(text)
            real_write(image, text, *rest)
        with mock.patch.object(race, "write", write):
            self.run_race([(6, ENTER), (7, lambda: on_track.append(1)), (7.1, texts.clear),
                           (12.5, texts.clear), (13, ENTER), (15, ESC)], camera=camera)
        self.assertNotIn(race.CANNOT_CALIBRATE[0], texts)           # gone after success
        moving = [p[0] for p in self.car.packets if p[2] != 128]
        self.assertGreater(moving[0] - self.car.packets[0][0], 12)  # Enter at 6 s was refused
        self.check_files()

    def test_no_video_at_all(self):
        camera = VideoCamera()
        camera.on = False
        frames, _, recorder = self.run_race([(1, ENTER), (2, ESC)], camera=camera)
        self.assertEqual((frames, recorder.saved, recorder.error), (0, 0, None))
        self.assertEqual({p[2] for p in self.car.packets}, {128})

    def test_killed(self):
        """The computer dies in the middle: the original video can still be played."""
        code = ("import sys, threading, os, time, json, test_race_tools as t, race;"
                "threading.Timer(9, lambda: os._exit(1)).start();"
                "c = t.VideoCamera();"
                "race.race({**t.load_car_config(), 'car_ip': '127.0.0.1'}, t.CONFIG, 5, sys.argv[1], 't',"
                " t.FakeWindow(lambda s: -1), space=lambda: False, open_capture=c.open)")
        subprocess.run([sys.executable, "-c", code, str(self.folder)], cwd=HERE, capture_output=True)
        self.assertGreater(count_frames(self.folder / "t_original.avi"), 60)
        self.assertGreater(len((self.folder / "t.csv").read_text().splitlines()), 50)


class ToolsTest(WithFolder):
    def setUp(self):
        super().setUp()
        (self.folder / "simulation").mkdir()
        for name in ("car_config.json", "config.json", "simulation/config.toml"):
            shutil.copyfile(HERE / name, self.folder / name)
        self.world = FakeWorld()
        self.addCleanup(self.world.close)
        car_tools.save_json(self.folder / "car_config.json",
                            {**TEST_CAR, "car_ip": "127.0.0.1", "control_port": self.world.car.port})
        self.before = {name: (self.folder / name).read_bytes() for name in ("config.json", "simulation/config.toml")}
        self.asked = []

    def run_tool(self, tool, answers, capture=None, **more):
        """answers: [(text that must be on the screen, key / keys / function(world))].
        Each answer is used once, in this order."""
        answers, current, keys = list(answers), {"lines": []}, []
        real_step = car_tools.Screen.step

        def step(screen, lines):
            current["lines"] = lines
            return real_step(screen, lines)

        def hand(seconds):
            if keys:
                return keys.pop(0)
            if answers and answers[0][0] in " ".join(map(str, current["lines"])):
                answer = answers[0][1]
                if callable(answer):
                    answer = answer()
                    if answer is None:
                        return -1               # not yet
                answers.pop(0)
                keys.extend(map(ord, answer[:-1]) if isinstance(answer, str) else [answer])
                if isinstance(answer, str):
                    keys.append(ENTER)
                return keys.pop(0)
            return -1
        settings = car_tools.Settings(self.folder)
        hand.left = answers
        connect = car_tools.Connection(settings, lambda title: FakeWindow(hand),
                                       **(capture or {"open_capture": self.world.open}), space=lambda: False)
        with mock.patch.object(car_tools.Screen, "step", step):
            result = car_tools.TOOLS[tool](settings, connect, self.folder, **more)
        self.assertEqual(answers, [])
        time.sleep(0.05)
        self.assertEqual({p[2] for p in self.world.car.packets[-9:]}, {128})     # stopped at the end
        return result

    def car_json(self):
        return json.loads((self.folder / "car_config.json").read_text(encoding="utf-8"))

    def simulation(self):
        return tomllib.loads((self.folder / "simulation/config.toml").read_text(encoding="utf-8"))

    def moved(self):
        position = self.world.position
        return ENTER if position > getattr(self, "was", 0) + 5 else None

    def remember(self):
        self.was = self.world.position
        return ENTER

    def test_lowest(self):
        with mock.patch.object(car_tools, "RAMP_SECONDS", 0.5):
            self.run_tool("lowest", [("round 1", self.remember), ("MOVES", self.moved), ("forward?", ord("1")),
                                     ("round 2", self.remember), ("MOVES", SPACE), ("you stopped it", ENTER),
                                     ("round 2", self.remember), ("MOVES", self.moved),
                                     ("round 3", self.remember), ("MOVES", self.moved),
                                     ("Lowest value", ENTER), ("Enter = save", ENTER), ("Saved in", ENTER)])
        self.assertEqual(self.car_json()["throttle_lowest_moving"], 133)
        self.assertEqual(self.car_json()["throttle_full"], 138)
        self.assertIn("Lowest speed", (self.folder / "output/car_measurements.txt").read_text())

    def test_lowest_of_a_car_that_drives_the_other_way(self):
        self.world.moves_at = 129
        self.run_tool("lowest", [("round 1", self.remember), ("MOVES", self.moved), ("forward?", ord("2")),
                                 ("round 1", ENTER), ("MOVES", ENTER), ("forward?", ord("1")),
                                 ("round 2", ENTER), ("MOVES", ENTER), ("round 3", ENTER), ("MOVES", ENTER),
                                 ("Lowest value", ENTER), ("Enter = save", ENTER), ("Saved in", ENTER)])
        self.assertEqual((self.car_json()["throttle_lowest_moving"], self.car_json()["throttle_full"]), (127, 121))
        car_tools.check_config(self.car_json())

    def test_circles(self):
        with mock.patch.object(car_tools, "CIRCLE_SECONDS", 1):
            self.run_tool("circles", [
                ("two rear wheels", "3.0\r"), ("circle to the LEFT", ENTER), ("motor value 129", UP),
                ("motor value 130", UP), ("motor value 131", DOWN), ("motor value 130", SPACE),
                ("Stopped.", ord("2")), ("circle to the LEFT", ENTER), ("Stopped by itself", ENTER),
                ("LEFT: diameter", "999\r"), ("Please type", "21.5\r"),
                ("circle to the RIGHT", ENTER), ("Stopped by itself", ENTER), ("RIGHT: diameter", "28\r"),
                ("Enter = save", ENTER), ("Saved in", ENTER), ("Which track", ord("2")),
                ("straight across", "11.2\r"), ("Enter = save", ENTER), ("Saved in", ENTER)])
        self.assertEqual(config_value(self.folder), 11.2)
        self.assertEqual(self.simulation()["tracks"]["board_real"]["lane_width_cm"], 11.2)
        steering = [p[1] for p in self.world.car.packets if p[2] != 128]
        self.assertEqual((steering[0], steering[-1], set(steering)), (64, 192, {64, 192}))
        expected = {"turning_diameter_left_cm": 18.5, "turning_diameter_right_cm": 25.0}
        config = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        self.assertEqual({k: config["controller"][k] for k in expected}, expected)
        self.assertEqual(self.simulation()["car_profiles"]["default"], expected)
        self.assertEqual(self.simulation()["car_profiles"]["wide_turning"]["turning_diameter_left_cm"], 25.5)
        # Nothing else in the files changed
        for name, old in self.before.items():
            new = (self.folder / name).read_bytes()
            changed = sum(a != b for a, b in zip(old.splitlines(), new.splitlines()))
            self.assertEqual((changed, len(old.splitlines())), (3, len(new.splitlines())), name)

    @unittest.skip("the delay test is not ready yet")
    def test_delay(self):
        car_tools.save_json(self.folder / "car_config.json", {"throttle_lowest_moving": 132})
        self.run_tool("delay", [("VIDEO DELAY", ENTER), ("Video delay", ENTER),
                                ("Motor value 132", ENTER), ("moving only 0", ENTER),   # too weak
                                ("Motor value 133", ENTER), ("Control delay", ENTER),
                                ("Enter = save", ENTER), ("Saved in", ENTER)],
                      look_at_screen=lambda value: setattr(self.world, "screen", value))
        found = self.simulation()["delay"]
        self.assertAlmostEqual(found["video_s"], 0.12, delta=0.05)
        self.assertAlmostEqual(found["command_s"], 0.08, delta=0.07)

    @unittest.skip("the delay test is not ready yet")
    def test_space_ends_all_the_short_drives(self):
        self.world.moves_at = 129
        self.run_tool("delay", [("VIDEO DELAY", ENTER), ("did not see", ord("2")), ("Video delay", "100\r"),
                                ("Motor value", ENTER), ("Do not touch", SPACE),
                                ("Motor value", lambda: self.assertEqual(self.world.position, 0) or ENTER),
                                ("Control delay", "50\r"), ("Enter = save", ord("2")), ("Not saved", ENTER)])
        self.assertEqual((self.folder / "simulation/config.toml").read_bytes(), self.before["simulation/config.toml"])

    def test_esc_saves_nothing(self):
        with self.assertRaises(car_tools.Quit):
            self.run_tool("circles", [("two rear wheels", "3\r"), ("LEFT", ENTER), ("motor value", ESC)])
        self.assertEqual({p[2] for p in self.world.car.packets[-9:]}, {128})
        self.assertEqual((self.folder / "config.json").read_bytes(), self.before["config.json"])

    def test_check(self):
        stream = WorldStream(self.world)
        self.addCleanup(stream.close)
        car_tools.save_json(self.folder / "car_config.json", {"video_url": stream.url})
        good = self.run_tool("check", [("Steering test", ENTER), ("What did", ord("2")),
                                       ("Enter = save", ENTER), ("Saved in", ENTER)],
                             capture={"open_capture": car_tools.open_stream})
        self.assertTrue(good, self.printed.getvalue())
        self.assertIn("EVERYTHING IS CONNECTED", self.printed.getvalue())
        self.assertEqual({p[2] for p in self.world.car.packets}, {128})      # the motor never ran
        self.assertEqual((self.car_json()["steering_full_left"], self.car_json()["steering_full_right"]), (192, 64))
        self.assertEqual(len(list(self.folder.glob("check_*.jpg"))), 1)

    def test_check_finds_the_problem(self):
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            port = unused.getsockname()[1]
        for change, message in (
                ({"video_url": f"rtsp://127.0.0.1:{port}/x"}, "video port"),
                ({"car_ip": "172.16.11.9"}, "same address in both"),
                ({"car_ip": "203.0.113.7", "video_url": "rtsp://203.0.113.7/x"}, "not the car's WiFi")):
            car_tools.save_json(self.folder / "car_config.json", change)
            self.printed.truncate(0)
            self.assertFalse(car_tools.network_ok(load_car_config(self.folder / "car_config.json")))
            self.assertIn(message, self.printed.getvalue())
            self.assertIn("PROBLEM", self.printed.getvalue())
            car_tools.save_json(self.folder / "car_config.json", {"car_ip": "127.0.0.1"})

    def test_record(self):
        settings = car_tools.Settings(self.folder)
        self.assertTrue(car_tools.record(settings, FakeWindow(lambda s: -1), self.folder, 4, self.world.open))
        path = next(self.folder.glob("record_*_original.avi"))
        self.assertAlmostEqual(count_frames(path) / cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS), 4, delta=0.5)
        self.assertEqual(self.world.car.packets, [])        # nothing was sent to the car
        self.world.on = False
        self.assertFalse(car_tools.record(settings, FakeWindow(press([(1, ESC)])), self.folder, 4, self.world.open))


if __name__ == "__main__":
    unittest.main()
