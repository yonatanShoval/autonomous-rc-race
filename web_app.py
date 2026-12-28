"""The phone app: one web page that starts, stops and shows the race.

  python web_app.py              then open the address that is printed
  python web_app.py --port 8080  if the usual port is taken

The page drives the simulated long board or the real car. Both use the same race program and the same
settings as both3.bat: this file only replaces the window of race.py by a web page, and for the
simulation also the car. STOP works in every state. Space on the computer stops the car too.

Page (web_page.html) -> web server (this file) -> race.py -> real car or simulated car
"""
import argparse
import json
import socket
import sys
import threading
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter, sleep

import cv2

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "simulation"))
import race
from auto_drive import make_config
from car_link import ENTER, ESC, SPACE, CarLink, load_car_config, space_pressed, stream_opener
from drive import MAP_HEIGHT, draw_map
from fast_laps import STRAIGHT
from lane_detector import LaneDetector
from live import LiveRecorder, write
from simulator import Simulator, load_config

RACE_FILE = HERE / "both3.bat"          # the final race command: the only place with the settings
CAR_FILE = HERE / "car_config_137.json"
MODES = ("board2", "car")               # the simulated long board, or the real car on any board
HAND_POWER, HAND_BACK = 28, -20         # Speed % of the arrow keys
HAND_WHEEL = {-1: 5, 0: 50, 1: 95}      # Wheel % of left, nothing, right
HAND_SECONDS = 0.6                      # without news from the keyboard the car stops
RECORD_FPS = 12
PAGE_SECONDS = 1.5                      # the real car stops when the page is silent for so long
KEYS_ROW = 24                           # the last row of the picture explains keys of race.py: not needed here
SIMULATION_SCALE = 21.3                 # the long board as the simulated camera sees it: "normal_scale" of config.json
# Measured on the real car: from a picture until the wheel turned. The time of the computer is a part of it.
WHOLE_DELAY_S = 0.40
# The simulated car, as measured on the real one
SIMULATED_CAR = {"curve": 1, "steering_response_s": 0.12, "speed_response_s": 0.35, "stick_percent": 12}


def race_options(path=RACE_FILE):
    """The options of the race command: method, max speed, seconds and changed settings."""
    line = next(line for line in path.read_text(encoding="utf-8").splitlines() if "race.py" in line)
    parser = argparse.ArgumentParser()
    parser.add_argument("--method")
    parser.add_argument("--max-speed", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--set", nargs="*", default=[])
    return parser.parse_args(line.split("race.py", 1)[1].split())


# ---------- The simulated car ----------

def percent(value, zero, full):
    """A byte of the car's packet back to percent."""
    return 100 * (value - zero) / (full - zero)


class SimulatedCar:
    """Gets the same bytes as the real car and returns its video, in real time.
    It has the functions of cv2.VideoCapture, for CarVideo."""

    def __init__(self, board, car_cfg):
        settings = load_config(profile="friday_car")
        settings["car"].update(SIMULATED_CAR)
        settings["rules"]["start_behind_line_cm"] = -STRAIGHT[board]
        self.board, self.settings, self.car_cfg = board, settings, car_cfg
        self.sim = Simulator(board, settings)
        self.begin = self.sim.referee.progress
        self.order, self.last, self.computer_s = (50.0, 0.0), perf_counter(), 0.03
        scale = MAP_HEIGHT / self.sim.track.image.shape[0]
        self.small = cv2.resize(self.sim.track.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.map_scale = self.sim.track.px_per_cm * scale

    def config(self):
        """config.json, with the camera and the road of the simulation. The road width is measured
        by the program, like on the real boards: the long board is the normal width."""
        config = make_config(self.settings, "board2")
        real = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
        config["track"]["road_width_cm"] = real["track"]["road_width_cm"]
        config["wide_road"]["normal_scale"] = SIMULATION_SCALE
        return config

    def computer_needs(self, seconds):
        """A slow computer must not make the whole delay longer than on the real car."""
        self.computer_s += 0.1 * (seconds - self.computer_s)
        others = self.settings["delay"]["video_s"] + self.settings["car"]["steering_response_s"]
        self.sim.car.command_delay = max(WHOLE_DELAY_S - others - self.computer_s, 0.0)

    def receive(self, steering, throttle):
        cfg = self.car_cfg
        center = cfg["steering_center"]
        side = "steering_full_right" if steering > center else "steering_full_left"
        turn = percent(steering, center, cfg[side]) / 2
        wheel = 50 + turn if steering > center else 50 - turn
        speed = 0.0
        if throttle >= cfg["throttle_lowest_moving"]:
            speed = percent(throttle, cfg["throttle_lowest_moving"], cfg["throttle_full"])
        elif throttle <= cfg["throttle_reverse_lowest"]:
            speed = -percent(throttle, cfg["throttle_reverse_lowest"], cfg["throttle_reverse_full"])
        self.order = wheel, speed

    def open(self, url):
        self.last = perf_counter()
        return self

    def read(self):
        sleep(max(self.last + self.sim.dt - perf_counter(), 0))
        now = perf_counter()
        # A slow computer gets fewer pictures, but the car keeps its real speed
        steps = max(round((now - self.last) / self.sim.dt), 1)
        self.last = now
        for _ in range(min(steps, 10) - 1):
            self.sim.move(*self.order)
        return True, self.sim.step(*self.order)

    def release(self):
        pass

    def laps(self):
        return max(int((self.sim.referee.progress - self.begin) / self.sim.track.length), 0)

    def map(self):
        return draw_map(self.sim, self.small, self.map_scale)


class NoRecorder:
    """The simulation is not saved. Same interface as LiveRecorder."""
    saved = dropped = 0
    error = None

    def __init__(self, *_, **__): pass
    def add_frame(self, *_): pass
    def add_result(self, result): pass
    def close(self): pass


class Film:
    """Records what the page shows, camera and map side by side, to an MP4 file."""

    def __init__(self, session):
        self.session, self.done = session, threading.Event()
        self.path = HERE / "output" / f"app_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        self.error = ""
        self.thread = threading.Thread(target=self._run, name="film", daemon=True)
        self.thread.start()

    def _run(self):
        video = None
        try:
            count, began = 0, perf_counter()
            while not self.done.is_set() and not self.session.ended:
                image = self.session.both()
                if video is None:
                    size = image.shape[1], image.shape[0]
                    video = self._open(size)
                # As many frames as the time that passed, so the film has the real speed
                while count <= (perf_counter() - began) * RECORD_FPS:
                    video.write(image)
                    count += 1
                self.done.wait(1 / RECORD_FPS)
        except Exception as error:
            self.error = str(error)
        finally:
            if video is not None:
                video.release()

    def _open(self, size):
        self.path.parent.mkdir(exist_ok=True)
        for system, code in ((cv2.CAP_MSMF, "avc1"), (cv2.CAP_ANY, "mp4v")):    # H.264 if Windows has it
            video = cv2.VideoWriter(str(self.path), system, cv2.VideoWriter_fourcc(*code), RECORD_FPS, size)
            if video.isOpened():
                return video
        raise OSError(f"cannot write {self.path}")

    def close(self):
        self.done.set()
        self.thread.join(timeout=10)


# ---------- One connection: from choosing the simulation or the car, until choosing again ----------

class Session:
    """Runs race.race() in its own thread. It is also the window of the race program:
    show() keeps the picture for the page and returns the key that the page pressed."""

    def __init__(self, mode):
        self.mode = mode
        self.keys, self.picture, self.car = deque(), None, None
        self.ready, self.ended, self.error = False, False, ""
        self.stop_now = threading.Event()
        self.page_time = perf_counter()
        self.command, self.began, self.ran = None, None, 0.0
        self.world = None
        self.manual, self.hand, self.hand_time = False, (50, 0), 0.0
        self.film = self.finished_film = None
        self.thread = threading.Thread(target=self._run, name="race")
        self.thread.start()

    def _run(self):
        try:
            options, car_cfg = race_options(), load_car_config(CAR_FILE)
            self.seconds = options.seconds
            if self.mode == "car":
                config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
                space, opener, recorder = space_pressed, stream_opener(car_cfg), LiveRecorder
            else:
                self.world = SimulatedCar(self.mode, car_cfg)
                config, space, opener, recorder = self.world.config(), lambda: False, self.world.open, NoRecorder
            race.choose_method(config, options.method, changes=options.set)
            self._watch(recorder)
            (HERE / "output").mkdir(exist_ok=True)
            name = f"web_{datetime.now():%Y%m%d_%H%M%S}"
            race.race(car_cfg, config, options.max_speed, HERE / "output", name, self,
                      space=lambda: self._stop_asked() or space(), open_capture=opener, seconds=options.seconds)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            print(f"The race program ended: {self.error}", file=sys.stderr)
        finally:
            self.ended = True

    def _watch(self, recorder):
        """race.py builds its own parts. These versions of them do the same, and tell the page what happens."""
        session = self

        class Car(CarLink):
            def __init__(self, *args, **kwargs):
                session.car = self
                super().__init__(*args, **kwargs)

            def drive(self, wheel, speed):
                if session.manual and session.world is not None:
                    wheel, speed = session.hand_command()
                super().drive(wheel, speed)

            def _send(self, steering, throttle):
                if session.world is None:
                    super()._send(steering, throttle)
                else:
                    self.sent = steering, throttle
                    session.world.receive(steering, throttle)

        class Detector(LaneDetector):
            def detect(self, image):
                began = perf_counter()
                lane = super().detect(image)
                if session.world is not None:
                    session.world.computer_needs(perf_counter() - began)
                session.ready = lane.calibrated
                return lane

        class Recorder(recorder):
            def add_result(self, result):
                session._result(result.command)
                super().add_result(result)

        race.CarLink, race.LaneDetector, race.LiveRecorder = Car, Detector, Recorder

    def _result(self, command):
        self.command = command
        if self.car is not None and self.car.status == "driving":
            if self.began is None and command.speed > 0:
                self.began = perf_counter()
            if self.began is not None:
                self.ran = min(perf_counter() - self.began, self.seconds)

    def _stop_asked(self):
        """Asked by the thread that sends to the car, 20 times per second."""
        if self.mode == "car" and self.car is not None and self.car.status == "driving" \
                and perf_counter() - self.page_time > PAGE_SECONDS:
            print("The page is silent: stopping the car")
            self.page_time = perf_counter()
            return True
        asked = self.stop_now.is_set()
        self.stop_now.clear()
        return asked

    # The window of race.py
    def show(self, picture):
        self.picture = picture
        return self.keys.popleft() if self.keys else -1

    def close(self):
        pass

    # The keyboard, in the simulation only
    def drive_by_hand(self, on):
        if self.world is None:
            return "Driving by hand works in the simulation only."
        if on != self.manual:
            self.stop()
            self.manual, self.hand = on, (50, 0)
        return ""

    def keyboard(self, turn, power):
        self.hand = HAND_WHEEL[turn], {1: HAND_POWER, 0: 0, -1: HAND_BACK}[power]
        self.hand_time = perf_counter()

    def hand_command(self):
        return self.hand if perf_counter() - self.hand_time < HAND_SECONDS else (50, 0)

    # Pictures for the page and for the film
    def view(self):
        image = self.picture[:-KEYS_ROW].copy()
        image[:40, 345:680] = 0         # the time is on the page; the lap counter of race.py is turned off
        if self.manual:
            image[:76, :330] = 0        # here the picture shows what the algorithm would do
            wheel, speed = self.hand_command()
            write(image, "DRIVING BY HAND", 10, 30, (0, 255, 255), 0.75, 2)
            write(image, f"Wheel: {wheel}%   Speed: {speed}%", 10, 60)
        return image

    def both(self):
        view, board = self.view(), self.world.map()
        height = view.shape[0]
        width = round(board.shape[1] * height / board.shape[0] / 2) * 2
        return cv2.hconcat([view, cv2.resize(board, (width, height), interpolation=cv2.INTER_AREA)])

    def record(self, on):
        if self.world is None or self.picture is None or self.ended:
            return "Recording works in the simulation, after the picture appears."
        if on and self.film is None:
            self.film = Film(self)
        elif not on and self.film is not None:
            self.film.close()
            film, self.film = self.film, None
            if film.error:
                return f"The recording failed: {film.error}"
            self.finished_film = film.path
        return ""

    # The buttons of the page
    def start(self):
        if self.ended or self.car is None or not self.ready:
            return "Not ready yet. Wait for the video."
        if self.car.status != "driving":
            print("START from the page")
            self.stop_now.clear()
            self.page_time = perf_counter()
            self.began, self.ran = None, 0.0
            if self.world is not None:
                self.world.begin = self.world.sim.referee.progress
            self.keys.append(ENTER)
        return ""

    def stop(self):
        if self.car is not None and self.car.status == "driving":
            print("STOP from the page")
        self.keys.clear()
        self.stop_now.set()
        if self.car is not None:
            self.car.stop("Stop")
        self.keys.append(SPACE)
        return ""

    def end(self):
        self.stop()
        if self.film is not None:
            self.record(False)
        self.keys.append(ESC)
        self.thread.join()

    def state(self):
        status = self.car.status if self.car is not None else ""
        driving = status == "driving" and not self.ended
        if self.error or self.ended:
            text = self.error or "Closed"
        elif self.picture is None or self.command is None:
            text = "Connecting..."
        elif status == "video lost":
            text = "Video lost"
        elif not self.ready:
            text = "Looking for the road..."
        elif driving:
            text = "Driving"
        elif status == "time is over":
            text = "Finished"
        else:
            text = "Ready" if self.ran == 0 else "Stopped"
        command = self.command
        wheel, speed = (command.wheel, command.speed) if command else (50, 0)
        if self.manual:
            wheel, speed = self.hand_command() if driving else (50, 0)
        return {"manual": self.manual, "simulation": self.world is not None, "recording": self.film is not None,
                "film": self.finished_film.name if self.finished_film else None,
                "mode": self.mode, "text": text, "driving": driving, "ready": self.ready and not self.ended,
                "wheel": round(wheel), "speed": round(speed),
                "seconds": round(self.ran, 1), "laps": self.world.laps() if self.world else None}


# ---------- The web server ----------

class App:
    def __init__(self):
        self.session, self.message = None, ""
        self.changing = threading.Lock()

    def choose(self, mode):
        """Close what is open, and connect to the simulation or to the car."""
        if mode not in MODES:
            return "Unknown mode"
        if not self.changing.acquire(blocking=False):
            return "Still closing the last run. Wait a moment."
        try:
            if self.session is not None:
                self.session.end()
            self.session = Session(mode)
            return ""
        finally:
            self.changing.release()

    def start(self):
        return self.session.start() if self.session else "Choose the simulation or the car first."

    def stop(self):
        return self.session.stop() if self.session else ""

    def order(self, name, value):
        """The switches of the simulation: hand/1, record/0, and the keys: keys/-1,1 (wheel, power)."""
        session = self.session
        if session is None:
            return "Choose the simulation first."
        if name == "keys":
            turn, power = (max(-1, min(1, int(number))) for number in value.split(","))
            session.keyboard(turn, power)
            return ""
        return session.drive_by_hand(value == "1") if name == "hand" else session.record(value == "1")

    def state(self):
        if self.changing.locked():
            return {"mode": None, "text": "Closing the last run and saving...", "driving": False, "ready": False}
        if self.session is None:
            return {"mode": None, "text": "Choose the simulation or the real car", "driving": False, "ready": False}
        return self.session.state()

    def picture(self, name):
        """One JPEG: what the car sees, or the board from above. None = nothing to show."""
        session, image = self.session, None
        if session is not None and name == "camera" and session.picture is not None:
            image = session.view()
        elif session is not None and name == "map" and session.world is not None:
            image = session.world.map()
        if image is None:
            return None
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()

    def close(self):
        if self.session is not None:
            self.session.end()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"       # one connection for many pictures

    def do_GET(self):
        app, path = self.server.app, self.path.split("?")[0]
        if path == "/":
            self._answer((HERE / "web_page.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/state":
            if app.session is not None:
                app.session.page_time = perf_counter()
            if self.path.endswith("?stop=1"):       # the second way of STOP, see web_page.html
                app.stop()
            self._answer(json.dumps(app.state()).encode(), "application/json")
        elif path in ("/camera.jpg", "/map.jpg"):
            image = app.picture(path[1:-4])
            self._answer(image or b"", "image/jpeg", 200 if image else 404)
        elif path == "/film.mp4" and app.session is not None and app.session.finished_film:
            film = app.session.finished_film
            self._answer(film.read_bytes(), "video/mp4", film=film.name)
        else:
            self._answer(b"Not found", "text/plain", 404)

    def do_POST(self):
        app, path = self.server.app, self.path
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if path == "/start":
            message = app.start()
        elif path == "/stop":
            message = app.stop()
        elif path.startswith("/choose/"):
            message = app.choose(path[len("/choose/"):])
        elif path.split("/")[1] in ("hand", "record", "keys") and path.count("/") == 2:
            try:
                message = app.order(*path[1:].split("/"))
            except ValueError:
                return self._answer(b"Bad value", "text/plain", 400)
        else:
            return self._answer(b"Not found", "text/plain", 404)
        self._answer(json.dumps({"message": message}).encode(), "application/json")

    def _answer(self, body, kind, code=200, film=None):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if film:
            self.send_header("Content-Disposition", f'attachment; filename="{film}"')
        self.end_headers()
        self.wfile.write(body)

    def handle(self):
        try:
            super().handle()
        except ConnectionError:         # the phone closed the page
            pass

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"       # on Windows it would allow two servers on one port


def make_server(port):
    server = Server(("", port), Handler)
    server.app = App()
    return server


def addresses():
    """The addresses of this computer in its networks."""
    try:
        found = {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        found = set()
    return sorted(ip for ip in found if not ip.startswith("127."))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args()
    port = args.port
    try:
        server = make_server(port)
    except OSError as error:
        sys.exit(f"Port {port} is taken. Is the app already open? Try: --port {port + 1}   ({error})")
    print(f"On this computer:  http://localhost:{port}")
    for ip in addresses():
        print(f"On a phone in the same WiFi:  http://{ip}:{port}")
    print("Ctrl+C = close")
    if args.open:
        webbrowser.open(f"http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("Closing...")
        server.app.close()


if __name__ == "__main__":
    main()
