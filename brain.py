"""Frame in, steering out. Two brains:

* "his"     - the project's own ClassicalLaneDetector + PurePursuitController
              (used when this folder sits inside that project)
* "simple"  - a small built-in middle-line follower
Neither one keeps a memory of the track. Brains produce steering only;
throttle is computed by the Engine speed-control layer.
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

W, H = 848, 478                   # frame size used by the whole app


@dataclass
class Result:
    steer: float                  # [-1, 1], +1 = left
    ok: bool                      # False = no line, do not trust steer
    overlay: np.ndarray


class SimpleBrain:
    name = "simple"

    def __init__(self):
        self.kp = 1.5
        self.kd = 0.6
        self.line = "auto"        # auto | white (on dark road) | black (on light road)
        self.reset()

    def reset(self):
        self._prev_err = 0.0
        self._anchor = None

    def _mask(self, gray):
        h, w = gray.shape
        line = self.line
        if line == "auto":
            road = np.median(gray[int(h * .6):, int(w * .2):int(w * .8)])
            line = "black" if road > 115 else "white"
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        op = cv2.MORPH_BLACKHAT if line == "black" else cv2.MORPH_TOPHAT
        diff = cv2.morphologyEx(gray, op, kernel)
        return cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)[1]

    def _find_points(self, mask):
        """Walk from the bottom band upwards, following the line nearest the last hit."""
        h, w = mask.shape
        points, x_prev, slope, gap = [], self._anchor or w / 2, 0.0, 0
        band = 9
        for y1 in range(h - 2, int(h * .52), -band):
            cols = np.flatnonzero(mask[y1 - band:y1].sum(axis=0) >= 2 * 255)
            runs = []
            if cols.size:
                for run in np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1):
                    if 2 <= run.size <= w * .14:
                        runs.append(float(run.mean()))
            expected = x_prev + slope
            gate = w * (.30 if not points else .09 + .03 * gap)
            best = min(runs, key=lambda x: abs(x - expected), default=None)
            if best is None or abs(best - expected) > gate:
                gap += 1
                continue
            if points:
                slope = (best - x_prev) / (gap + 1)
            points.append((best, y1 - band / 2))
            x_prev, gap = best, 0
        return points

    def process(self, frame, current_speed_mps: float = 0.0):
        small = cv2.resize(frame, (W // 2, H // 2))
        points = self._find_points(self._mask(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
        overlay = frame.copy()
        if len(points) < 2:
            self._anchor = None
            return Result(0.0, False, overlay)
        xs, ys = np.array([p[0] for p in points]), np.array([p[1] for p in points])
        fit = np.polyfit(ys, xs, 2 if len(points) >= 6 else 1)
        self._anchor = float(xs[0])
        look_y = max(ys.min(), min(ys.max(), small.shape[0] * .70))
        look_x = float(np.polyval(fit, look_y))
        err = (look_x - small.shape[1] / 2) / (small.shape[1] / 2)
        steer = -(self.kp * err + self.kd * (err - self._prev_err))
        self._prev_err = err
        curve = [(int(2 * np.polyval(fit, y)), int(2 * y)) for y in np.linspace(ys.min(), ys.max(), 20)]
        cv2.polylines(overlay, [np.array(curve)], False, (0, 255, 255), 5, cv2.LINE_AA)
        cv2.circle(overlay, (int(2 * look_x), int(2 * look_y)), 10, (0, 0, 255), -1, cv2.LINE_AA)
        return Result(max(-1.0, min(1.0, steer)), True, overlay)


class HisBrain:
    """Adapter around the project's own ClassicalLaneDetector + PurePursuitController
    (used when this folder sits inside that project)"""

    name = "his"

    def __init__(self, root: Path):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from control.pure_pursuit import PurePursuitConfig, PurePursuitController
        from perception.lane_detector import (ClassicalLaneDetector, DetectorConfig,
                                              render_debug_overlay)
        from sim.interfaces import CameraFrame
        self._Frame = CameraFrame
        self._draw = render_debug_overlay
        self.detector = ClassicalLaneDetector(DetectorConfig())
        self.controller = PurePursuitController(PurePursuitConfig(cruise_speed_mps=0.45))
        self.reset()

    def reset(self):
        self._n = 0
        self._last = time.time()
        self.detector.reset()
        self.controller.reset()

    def process(self, frame, current_speed_mps: float = 0.0):
        now = time.time()
        dt, self._last = min(0.2, max(0.01, now - self._last)), now
        self._n += 1
        packet = self._Frame(image=frame, frame_index=self._n, timestamp_seconds=now,
                             source_name="car", frame_valid=True, fault_active="NONE")
        seen = self.detector.detect(packet)
        seen.frame_age_s = 0.0
        cmd = self.controller.compute(seen, current_speed_mps=current_speed_mps, dt=dt)
        try:
            overlay = self._draw(frame, seen, show_mask_inset=False, controller_label=cmd.mode,
                                 steer_pct=None, speed_pct=None)
        except Exception:                      # drawing must never stop driving
            overlay = frame.copy()
        ok = bool(seen.valid or cmd.mode in ("STALE_HOLD", "RECOVERY_SLOW")) and cmd.mode != "SAFE_STOP" and cmd.brake < 0.9
        # Expose target speed for Engine's speed-control layer
        self.last_target_speed_mps = float(cmd.target_speed_mps)
        return Result(max(-1.0, min(1.0, float(cmd.steer))), ok, overlay)


def find_his_project(app_dir: Path):
    for root in (app_dir.parent, app_dir, app_dir.parent.parent):
        if ((root / "control" / "pure_pursuit.py").is_file()
                and (root / "perception" / "lane_detector.py").is_file()):
            return root
    return None


def load_brains(app_dir: Path):
    """Return ({name: brain}, message for the page)."""
    brains = {"simple": SimpleBrain()}
    root = find_his_project(app_dir)
    if root is None:
        return brains, "project code not found - using the built-in brain"
    try:
        brains["his"] = HisBrain(root)
        return brains, f"project code loaded from {root}"
    except Exception as exc:
        return brains, f"project code failed to load: {type(exc).__name__}: {exc}"