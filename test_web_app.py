"""Checks of the phone app, through real HTTP. No car is needed.  python -m unittest test_web_app"""
import json
import threading
import unittest
import urllib.error
import urllib.request
from time import perf_counter, sleep
from unittest import mock

import web_app
from car_link import THROTTLE_STOP
from fake_car import WorldStream
from simulator import Simulator
from test_car_link import FakeCar


class StandingCamera:
    """The video of a car that stands on the long board."""
    def __init__(self):
        self.picture = Simulator("board2").reset()

    def image(self):
        return self.picture


class WebAppTest(unittest.TestCase):
    def setUp(self):
        self.server = web_app.make_server(0)
        self.address = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.app.close()
        self.server.shutdown()
        self.server.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.address + path, timeout=10) as answer:
            return answer.read()

    def state(self):
        return json.loads(self.get("/state"))

    def post(self, path):
        request = urllib.request.Request(self.address + path, method="POST", data=b"")
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.loads(answer.read())["message"]

    def wait(self, good, seconds=20):
        end = perf_counter() + seconds
        while not good(self.state()):
            self.assertLess(perf_counter(), end, self.state())
            sleep(0.05)

    def test_settings_come_from_the_race_command(self):
        options = web_app.race_options()
        self.assertEqual((options.method, options.max_speed, options.seconds), ("memory", 28, 60))
        self.assertIn("look_ahead_cm=14", options.set)

    def test_nothing_chosen(self):
        self.assertIn(b"START", self.get("/"))
        self.assertIsNone(self.state()["mode"])
        self.assertIn("Choose", self.post("/start"))
        self.assertEqual(self.post("/stop"), "")
        self.assertRaises(urllib.error.HTTPError, self.get, "/camera.jpg")

    def test_simulation_start_and_stop(self):
        self.assertEqual(self.post("/choose/board2"), "")
        self.wait(lambda s: s["ready"])
        self.assertFalse(self.state()["driving"])           # nothing moves before START
        car = self.server.app.session.world.sim.car
        self.assertEqual(car.speed, 0)
        self.assertEqual(self.post("/start"), "")
        self.wait(lambda s: s["driving"] and s["seconds"] > 3)
        self.assertGreater(car.speed, 5)
        for name in ("/camera.jpg", "/map.jpg"):
            self.assertEqual(self.get(name)[:2], b"\xff\xd8")
        self.post("/stop")
        sleep(0.1)
        self.assertEqual(self.server.app.session.car.sent[1], THROTTLE_STOP)
        sleep(1.5)
        self.assertFalse(self.state()["driving"])
        self.assertLess(abs(car.speed), 1)
        self.assertEqual(self.server.app.session.world.sim.referee.exits["one_wheel"], 0)

    def test_keyboard_and_recording(self):
        self.assertIn("Choose", self.post("/hand/1"))
        self.post("/choose/board2")
        self.wait(lambda s: s["ready"])
        self.post("/hand/1")
        self.post("/record/1")
        self.post("/start")
        self.wait(lambda s: s["driving"])
        session = self.server.app.session
        sleep(0.8)
        self.assertLess(abs(session.world.sim.car.speed), 0.5)      # no key, no movement
        for _ in range(15):
            self.post("/keys/1,1")
            sleep(0.1)
        self.assertEqual((self.state()["wheel"], self.state()["speed"]), (95, 28))
        self.assertGreater(session.world.sim.car.speed, 5)
        sleep(2.5)                                                  # the keyboard is silent
        self.assertLess(abs(session.world.sim.car.speed), 1)
        self.assertEqual(self.post("/record/0"), "")
        self.assertEqual(self.get("/film.mp4")[4:8], b"ftyp")
        session.finished_film.unlink()

    def test_real_car_mode_with_a_fake_car(self):
        """The bytes really go out over the network, and STOP really stops them."""
        fake, stream = FakeCar(), WorldStream(StandingCamera())
        config = {**web_app.load_car_config(web_app.CAR_FILE), "car_ip": "127.0.0.1",
                  "control_port": fake.port, "video_url": stream.url}
        with mock.patch.object(web_app, "load_car_config", lambda path: config), \
                mock.patch.object(web_app, "LiveRecorder", web_app.NoRecorder):
            self.post("/choose/car")
            self.wait(lambda s: s["ready"])
            self.post("/start")
            self.wait(lambda s: s["driving"] and s["speed"] > 0)
            self.assertGreater(fake.packets[-1][2], THROTTLE_STOP)
            self.post("/stop")
            sleep(0.2)
            self.assertEqual(fake.packets[-1][2], THROTTLE_STOP)
            self.assertEqual(fake.refused, 0)
            self.assertFalse(self.state()["driving"])
            self.assertIn("simulation only", self.post("/hand/1"))      # nobody drives the real car by hand
            # The second way of STOP, without the /stop message
            self.post("/start")
            self.wait(lambda s: s["driving"] and s["speed"] > 0)
            self.get("/state?stop=1")
            sleep(0.2)
            self.assertEqual(fake.packets[-1][2], THROTTLE_STOP)
            # The page disappears: the car stops by itself
            self.post("/start")
            self.wait(lambda s: s["driving"] and s["speed"] > 0)
            sleep(web_app.PAGE_SECONDS + 0.5)
            self.assertEqual(fake.packets[-1][2], THROTTLE_STOP)
            self.assertFalse(self.state()["driving"])


if __name__ == "__main__":
    unittest.main()
