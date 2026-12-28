"""Glue: source (car / sim / video) -> brain -> command -> recording.

Architecture:
- Brain:      steering only (Result.steer, Result.ok, Result.overlay)
- SpeedCtrl:  dynamic throttle/brake from target_speed_mps vs current_speed_mps
- Engine:     ties source, brain, speed control, actuator, and recording together

Recording is enabled ONLY in REAL (car) mode. SIM and video sources never record.
"""
import csv
import threading
import time
from pathlib import Path

import cv2

from brain import H, W, load_brains
from car import CENTER, MAX_THROTTLE, CarLink, steer_to_byte
from minisim import Sim

APP_DIR = Path(__file__).resolve().parent
HOLD_LOST_S = 0.7
STALE_VIDEO_S = 0.5
NO_PHONE_S = 2.0
THROTTLE_TO_MPS = 0.035


class Recorder:
    def __init__(self, fps):
        self.dir = APP_DIR / "recordings" / time.strftime("%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw = cv2.VideoWriter(str(self.dir / "original.mp4"), fourcc, fps, (W, H))
        self.over = cv2.VideoWriter(str(self.dir / "overlay.mp4"), fourcc, fps, (W, H))
        self.file = open(self.dir / "commands.csv", "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["time", "frame", "wheel", "speed"])
        self.n, self.fps = 0, fps

    def add(self, frame, overlay, wheel, speed):
        self.raw.write(frame)
        self.over.write(overlay)
        self.csv.writerow([f"{self.n / self.fps:.3f}", self.n, wheel, speed])
        self.n += 1

    def close(self):
        self.raw.release()
        self.over.release()
        self.file.close()


class SpeedController:
    """Closed-loop speed control: throttle/brake from target vs current speed.

    Keeps acceleration/deceleration within physically plausible limits.
    Does not touch steering; steering is the Brain's responsibility.
    """

    def __init__(self, kp=2.6, ki=0.5, max_accel_mps2=1.75, max_decel_mps2=3.20):
        self.kp = kp
        self.ki = ki
        self.max_accel_mps2 = max_accel_mps2
        self.max_decel_mps2 = max_decel_mps2
        self._planned_speed_mps = 0.0
        self._integral = 0.0

    def compute(self, target_speed_mps, current_speed_mps, dt):
        """Return (throttle [0,1], brake [0,1], planned_speed_mps)."""
        dt_safe = max(1e-3, float(dt))
        if target_speed_mps > self._planned_speed_mps:
            self._planned_speed_mps = min(
                target_speed_mps,
                self._planned_speed_mps + self.max_accel_mps2 * dt_safe,
            )
        else:
            self._planned_speed_mps = max(
                target_speed_mps,
                self._planned_speed_mps - self.max_decel_mps2 * dt_safe,
            )
        err = self._planned_speed_mps - current_speed_mps
        self._integral += err * dt_safe
        self._integral = max(-1.0, min(1.0, self._integral))
        if err < -0.02:
            throttle = 0.0
            brake = max(0.0, min(1.0, 2.2 * (-err)))
        else:
            throttle = max(0.0, min(1.0, self.kp * err + self.ki * self._integral + 0.14))
            brake = 0.0
        return throttle, brake, self._planned_speed_mps

    def reset(self):
        self._planned_speed_mps = 0.0
        self._integral = 0.0


class Engine:
    def __init__(self, use_realistic_sim: bool = False, track_name: str = "board1"):
        self.brains, self.brain_message = load_brains(APP_DIR)
        self.cfg = {"throttle": 138, "kp": 1.5, "flip": False, "line": "auto",
                    "brain": "his" if "his" in self.brains else "simple",
                    "record": True, "video": "",
                    "noise_scale": 0.25, "backdrop_scale": 0.5}
        self.lock = threading.RLock()
        self.source, self.car, self.sim, self.video = "off", None, None, None
        self.driving, self.reason, self.recorder, self.jpeg = False, "not connected", None, None
        self.steer, self.wheel, self.speed_pct, self.line_ok = 0.0, 50, 0, False
        self.last_poll = time.time()
        self._seen, self._lost_since, self._alive = -1, None, True
        self._use_realistic_sim = use_realistic_sim
        self._track_name = track_name
        self.mode = "SIM"  # SIM | MOCK | REAL

        # --- Speed control layer (Engine-owned, works with either Brain) ---
        self._speed_ctrl = SpeedController()
        self._target_speed_mps = 0.0
        self._current_speed_mps = 0.0
        self._jpeg_overlay = None  # overlay waiting for JPEG encode outside the lock

        self.thread = threading.Thread(target=self._loop, daemon=True)

    # ---- actions from the page ------------------------------------------
    def configure(self, values):
        with self.lock:
            for key, value in values.items():
                # Handle non-cfg keys first
                if key == "mode" and value in ("SIM", "MOCK", "REAL"):
                    self.mode = value
                    continue
                if key == "track_name":
                    self._track_name = value
                    continue
                if key not in self.cfg:
                    continue
                kind = type(self.cfg[key])
                value = bool(value) if kind is bool else kind(value)
                if key == "throttle":
                    value = max(CENTER, min(MAX_THROTTLE, value))
                if key == "kp":
                    value = max(0.3, min(4.0, value))
                if key == "brain" and value not in self.brains:
                    continue
                self.cfg[key] = value

    def connect(self, source):
        with self.lock:
            self.disconnect()
            if source == "car":
                self.car = CarLink()
            elif source == "sim":
                if self._use_realistic_sim:
                    from sim.engine_bridge import SimEngineBridge
                    from sim.run import UnifiedSimulator
                    unified = UnifiedSimulator(
                        track_name=self._track_name,
                        noise_scale=self.cfg.get("noise_scale", 0.25),
                        backdrop_scale=self.cfg.get("backdrop_scale", 0.5),
                        render_backdrop=self.cfg.get("render_backdrop", False),
                    )
                    self.sim = SimEngineBridge(unified)
                else:
                    self.sim = Sim(dark=self.cfg["line"] != "black")
            elif source == "mock":
                from car import MockCarLink
                self.car = MockCarLink()
            elif source == "video":
                self.video = cv2.VideoCapture(self.cfg["video"].strip().strip('"'))
                if not self.video.isOpened():
                    self.video, self.reason = None, "cannot open that video file"
                    return
            else:
                return
            self.source, self.reason, self._seen = source, "connected, press START", -1
            if source == "car" and self.mode == "REAL":
                self.reason = "REAL mode - waiting for camera + arming"
            elif source == "mock":
                self.reason = "MOCK mode - connected, press START"
            elif source == "car":
                self.reason = "REAL mode - waiting for camera"
            self.line_ok, self.steer, self.wheel = False, 0.0, 50
            if source == "car":
                self.reason = "waiting for the camera"

    def disconnect(self):
        with self.lock:
            self.stop("not connected")
            if self.car:
                self.car.close()
            if self.video:
                self.video.release()
            self.source, self.car, self.sim, self.video, self.jpeg = "off", None, None, None, None

    def start(self):
        with self.lock:
            if self.source == "off":
                self.reason = "connect first"
                return
            # MOCK mode has no camera; skip the stale-video check
            if self.source != "mock" and self.car and self.car.latest()[2] > STALE_VIDEO_S:
                self.reason = "no live video yet - not starting"
                return
            for brain in self.brains.values():
                brain.reset()
            if self.sim:
                self.sim.reset()
            self._speed_ctrl.reset()
            self._target_speed_mps = 0.0
            self._current_speed_mps = 0.0
            self.driving, self.reason, self._lost_since = True, "driving", None
            self.last_poll = time.time()

    def stop(self, reason="stopped"):
        with self.lock:
            self.driving, self.reason, self.speed_pct = False, reason, 0
            if self.car:
                self.car.command = (CENTER, CENTER)
            if self.recorder:
                self.recorder.close()
                self.recorder = None

    def wiggle(self):
        """Turn the wheels left, right, centre with the motor off."""
        car = self.car
        if not car or self.driving:
            return
        for steer in (1.0, -1.0, 0.0):
            car.command = (steer_to_byte(steer, self.cfg["flip"]), CENTER)
            time.sleep(0.6)

    # ---- control loop ---------------------------------------------------

    def tick(self, now=None, dt=0.04):
        """Process one frame. Returns False when there is nothing to do."""
        now = time.time() if now is None else now
        with self.lock:
            if self.car:
                frame, number, age = self.car.latest()
                if self.driving and age > STALE_VIDEO_S:
                    self.stop("STOPPED: video lost")
                if frame is None or number == self._seen:
                    return False
                self._seen = number
            elif self.sim:
                frame = self.sim.camera()
            elif self.video:
                ok, frame = self.video.read()
                if not ok:
                    self.stop("video finished")
                    self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    return False
            else:
                return False

            if self.car and not self.driving and self.reason in ("waiting for the camera",
                                                               "no live video yet - not starting"):
                self.reason = "connected, press START"
            if frame.shape[:2] != (H, W):
                frame = cv2.resize(frame, (W, H))
            brain = self.brains[self.cfg["brain"]]
            if brain.name == "simple":
                brain.kp, brain.line = self.cfg["kp"], self.cfg["line"]
            try:
                result = brain.process(frame, current_speed_mps=self._current_speed_mps)
            except Exception as exc:
                self.stop(f"STOPPED: {brain.name} code error: {type(exc).__name__}: {exc}")
                return False
            self.line_ok = result.ok

            if result.ok:
                self.steer, self._lost_since = result.steer, None
            elif self._lost_since is None:
                self._lost_since = now
            # MOCK mode has no real camera/line, so don't stop on lost line
            if self.driving and self._lost_since is not None and now - self._lost_since > HOLD_LOST_S and self.mode != "MOCK":
                self.stop("STOPPED: lost the line")
            if self.driving and self.car and time.time() - self.last_poll > NO_PHONE_S:
                self.stop("STOPPED: page not responding")

            # --- Speed control: dynamic throttle from target vs current speed ---
            if self.driving:
                # Use dynamic target speed when available (from HisBrain's
                # PurePursuitController), otherwise fall back to fixed throttle
                # from config (open-loop, original behavior for SimpleBrain).
                brain_target = getattr(brain, "last_target_speed_mps", None)
                if brain_target is not None and brain_target > 0:
                    self._target_speed_mps = brain_target
                    if self.sim and hasattr(self.sim, "_current_speed_mps"):
                        self._current_speed_mps = self.sim._current_speed_mps
                    else:
                        self._current_speed_mps = self._target_speed_mps
                    throttle_norm, brake_norm, planned = self._speed_ctrl.compute(
                        self._target_speed_mps, self._current_speed_mps, dt
                    )
                else:
                    # Open-loop: fixed throttle from config (original behavior)
                    throttle_byte = self.cfg["throttle"]
                    self._target_speed_mps = max(0, throttle_byte - CENTER) * THROTTLE_TO_MPS
                    if self.sim and hasattr(self.sim, "_current_speed_mps"):
                        self._current_speed_mps = self.sim._current_speed_mps
                    else:
                        self._current_speed_mps = self._target_speed_mps
                    throttle_norm = (throttle_byte - CENTER) / (MAX_THROTTLE - CENTER)
                    brake_norm = 0.0
            else:
                throttle_norm, brake_norm = 0.0, 0.0
                self._target_speed_mps = 0.0
                self._current_speed_mps = 0.0
                throttle_byte = CENTER

            # Convert normalized throttle back to byte (closed-loop) or keep
            # the config byte (open-loop); clamp to valid range.
            if getattr(brain, "last_target_speed_mps", None) is not None and brain.last_target_speed_mps > 0:
                throttle_byte = int(round(CENTER + throttle_norm * (MAX_THROTTLE - CENTER)))
                brake_byte = int(round(CENTER + brake_norm * (MAX_THROTTLE - CENTER)))
            else:
                # Open-loop: fixed throttle from config (original behavior)
                throttle_byte = self.cfg["throttle"]
                brake_byte = CENTER
            throttle_byte = max(CENTER, min(MAX_THROTTLE, throttle_byte))
            brake_byte = max(CENTER, min(MAX_THROTTLE, brake_byte))

            steer_byte = steer_to_byte(self.steer, self.cfg["flip"])
            if self.car:
                self.car.command = (steer_byte if self.driving else CENTER, throttle_byte)
            if self.sim and self.driving:
                self.sim.step(steer_byte, throttle_byte, dt, brake_byte)

            self.wheel = int(round(50 - self.steer * 50))
            self.speed_pct = int(round(100 * (throttle_byte - CENTER) / (MAX_THROTTLE - CENTER)))
            overlay = result.overlay
            if overlay.shape[:2] != (H, W):
                overlay = cv2.resize(overlay, (W, H))
            # Frame from camera is already WxH in the common case; the resize
            # above handles any mismatch. No additional resize needed.
            for i, text in enumerate((f"Wheel: {self.wheel}%", f"Speed: {self.speed_pct}%")):
                cv2.putText(overlay, text, (W - 230, H - 60 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 255, 0), 2, cv2.LINE_AA)
            if self.driving and self.cfg["record"] and self.source == "car" and self.mode == "REAL":
                if self.recorder is None:
                    fps = self.video.get(cv2.CAP_PROP_FPS) if self.video else 25.0
                    self.recorder = Recorder(fps or 25.0)
                self.recorder.add(frame, overlay, self.wheel, self.speed_pct)
            # Store overlay for JPEG encoding outside the RLock.
            # This reduces lock hold time so web UI polling (/status, /frame.jpg)
            # does not block the control loop.
            self._jpeg_overlay = overlay

        # JPEG encode outside the RLock to reduce lock hold time and
        # prevent web UI polling from blocking the control loop.
        overlay = getattr(self, "_jpeg_overlay", None)
        if overlay is not None:
            self.jpeg = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            self._jpeg_overlay = None

        return True

    def _loop(self):
        while self._alive:
            start = time.time()
            busy = self.tick()
            wait = 0.04 - (time.time() - start) if (busy and not self.car) else 0.005
            time.sleep(max(0.001, wait))

    def status(self):
        with self.lock:
            sim = self.sim
            problem = (self.car.video_error or self.car.send_error) if self.car else ""
            return {"source": self.source, "mode": self.mode, "driving": self.driving, "reason": self.reason,
                    "problem": problem, "has_video": self.jpeg is not None, "line_ok": self.line_ok,
                    "wheel": self.wheel, "speed": self.speed_pct, "brain_message": self.brain_message,
                    "brains": list(self.brains), "cfg": self.cfg,
                    "laps": sim.laps if sim else None,
                    "lap_time": sim.lap_time if sim else None,
                    "off": sim.off_events if sim else None,
                    "track_name": self._track_name,
                    "recording": self.mode == "REAL" and self.recorder is not None,
                    "recording_dir": str(self.recorder.dir) if self.recorder else None,
                    "current_speed_mps": self._current_speed_mps,
                    "target_speed_mps": self._target_speed_mps,
                    "throttle": (self.speed_pct / 100.0) if self.speed_pct else 0.0,
                    "steer": self.steer}

    def shutdown(self):
        self._alive = False
        self.disconnect()