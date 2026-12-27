"""Shared by race.py and car_tools.py: the window, and recording of live video."""
import ctypes
import queue
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2

from car_link import ESC, CarVideo, open_stream
from controller import Command
from output import Recorder

GREEN, RED, WHITE, GRAY = (0, 255, 0), (60, 60, 255), (255, 255, 255), (180, 180, 180)


def fit(image, size):
    if (image.shape[1], image.shape[0]) == tuple(size):
        return image
    return cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)


def write(image, text, x, y, color=WHITE, size=0.55, thickness=1):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


class Window:
    """Shows a picture and returns the key that was pressed, or -1."""

    def __init__(self, title):
        self.title = title
        cv2.namedWindow(title)
        cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)

    def show(self, image):
        cv2.imshow(self.title, image)
        key = cv2.waitKeyEx(1)
        closed = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1
        return ESC if closed else key

    def close(self):
        cv2.destroyAllWindows()


class RecordedVideo(CarVideo):
    """The car's video. Every frame also goes to the recorder, even if the
    detector is too slow to use it. Frames keep their original size."""

    def __init__(self, url, on_frame, open_capture=open_stream):
        self._on_frame = on_frame
        super().__init__(url, open_capture=open_capture)

    def _keep(self, image):
        super()._keep(image)
        self._on_frame(*self._frame)


@dataclass
class Result:
    """What the program decided for one frame."""
    number: int
    command: Command
    frame: object       # the picture with the overlay, or None: the recorder draws it
    draw: object        # function: draws the same overlay on another picture


class LiveRecorder:
    """Saves in its own thread, so the driving never waits for the disk.

      NAME_original.avi    every frame that arrived. Can be played even if the
                           computer crashed in the middle.
      NAME_overlay.mp4     the same frames with the overlay
      NAME.csv             time, frame, wheel, speed: one row per frame

    A frame that the detector skipped gets the command that was active then.
    overlay_later: the overlay video is made in close(), after the drive, so the computer
    is free for the steering.
    With size=None only the original video is saved.
    A problem with the disk does not stop the car: look at `error`."""

    def __init__(self, folder, name, size=None, overlay_later=False):
        self.folder, self.name, self.size = Path(folder), name, size
        self.folder.mkdir(parents=True, exist_ok=True)
        self.original_path = self.folder / f"{name}_original.avi"
        self.saved = self.dropped = 0
        self.later = [] if overlay_later else None      # (command, draw) of every saved frame
        self.fps = self.error = None
        self._original = self._recorder = self._last = None
        self._start = []            # frames kept until the frame rate is known
        self._early = []            # results that came before that
        self._pending = deque()     # frames waiting for their result
        self._queue = queue.Queue()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="recorder")
        self._thread.start()

    def add_frame(self, number, time, image):
        if self._closing.is_set() or self.error:
            return
        if self._queue.qsize() > 250:       # the disk is too slow: protect the memory
            self.dropped += 1
        else:
            self._queue.put((number, time, image))

    def add_result(self, result):
        if not self._closing.is_set() and not self.error:
            self._queue.put(result)

    def close(self):
        """Finish the files. Safe to call twice."""
        self._closing.set()
        self._thread.join(timeout=30)
        if self.later and not self.error and not self._thread.is_alive():
            self._make_overlay()

    def _make_overlay(self):
        """Read the original video again and draw on it. Ctrl+C skips the rest."""
        print(f"Making the overlay video ({len(self.later)} frames). Ctrl+C = skip")
        results, self.later = self.later, None
        source = cv2.VideoCapture(str(self.original_path))
        recorder = Recorder(self.folder, f"{self.name}_temporary", self.fps, self.size)
        try:
            for command, draw in results:
                ok, image = source.read()
                if not ok:
                    break
                image = fit(image, self.size)
                recorder.video.write(draw(image) if draw else image)
        except KeyboardInterrupt:
            print("Skipped")
        finally:
            source.release()
            recorder.close()
            recorder.csv_path.unlink()
            recorder.video_path.replace(self.folder / f"{self.name}_overlay.mp4")

    # ---------- the recorder thread ----------
    def _run(self):
        try:
            while True:
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    if self._closing.is_set() or not threading.main_thread().is_alive():
                        break
                    continue
                if isinstance(item, Result):
                    self._add_result(item)
                elif self.fps is None:
                    self._start.append(item)
                    if item[1] - self._start[0][1] >= 2:
                        self._open_files()
                else:
                    self._add_frame(*item)
            if self._start:
                self._open_files()          # shorter than 2 seconds
            self._write_pending()
        except Exception as error:
            self.error = f"RECORDING FAILED: {error}"
            print(self.error, file=sys.stderr)
        finally:
            for file in (self._original, self._recorder):
                if file is not None:
                    file.release() if file is self._original else file.close()

    def _open_files(self):
        """The car does not tell its frame rate, so measure it. The first half
        second is not counted, because old frames can arrive there together."""
        times = [time for _, time, _ in self._start]
        times = [t for t in times if t >= times[0] + 0.5]
        self.fps = 25.0
        if len(times) > 5:
            self.fps = min(max((len(times) - 1) / max(times[-1] - times[0], 1e-6), 1.0), 60.0)
        height, width = self._start[0][2].shape[:2]
        self._original_size = (width, height)
        self._original = cv2.VideoWriter(str(self.original_path), cv2.VideoWriter_fourcc(*"MJPG"),
                                         self.fps, self._original_size)
        if not self._original.isOpened():
            raise OSError(f"cannot write {self.original_path}")
        if self.size:
            self._recorder = Recorder(self.folder, self.name, self.fps, self.size, video=self.later is None)
        frames, self._start = self._start, []
        for frame in frames:
            self._add_frame(*frame)
            while self._early and self._early[0].number <= frame[0]:
                self._add_result(self._early.pop(0))

    def _add_frame(self, number, time, image):
        self._original.write(fit(image, self._original_size))
        self.saved += 1
        if self._recorder:
            self._pending.append((number, time, image))
            if len(self._pending) > 50:     # the main program is stuck
                self._write_pending()
            if self.saved % 25 == 0:
                self._recorder.file.flush()

    def _add_result(self, result):
        if self.fps is None:
            self._early.append(result)
            return
        self._write_pending(result.number)
        if self._pending and self._pending[0][0] == result.number:
            number, time, image = self._pending.popleft()
            self._save(time, number, result.command, result.draw, image, result.frame)
        self._last = result

    def _write_pending(self, before=float("inf")):
        """Frames without a result of their own."""
        while self._pending and self._pending[0][0] < before:
            number, time, image = self._pending.popleft()
            last = self._last
            self._save(time, number, last.command if last else Command(), last.draw if last else None, image)

    def _save(self, time, number, command, draw, image, ready=None):
        if self.later is not None:
            self.later.append((command, draw))
        elif ready is None:
            image = fit(image, self.size)
            ready = draw(image) if draw else image
        self._recorder.add(time, number, command, ready)


_handlers = []


def finish_when_window_closes(recorder):
    """Closing the terminal window kills Python without running `finally`.
    Call this BEFORE creating CarLink: Windows runs the newest handler first,
    so the car is stopped first and the files are finished after it."""
    if sys.platform != "win32":
        return

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
    def handler(event):
        if event != 0:                      # 0 is Ctrl+C, which Python handles well
            recorder.close()
        return 0
    _handlers.append(handler)               # must stay in memory
    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, 1)
