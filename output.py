"""Draws the result on the frame, and saves the overlay video and the CSV."""
import csv
from pathlib import Path

import cv2
import numpy as np

YELLOW, CYAN, WHITE = (0, 255, 255), (255, 255, 0), (255, 255, 255)


def draw_overlay(image, lane, command, view):
    """Center line in yellow, target point in cyan, Wheel and Speed as text."""
    frame = image.copy()
    if lane.center is not None and lane.source != "none":
        line = view.to_image(lane.center, lane.horizon)
        # thin line when it is only remembered from earlier frames
        thickness = 2 if lane.source == "memory" else 5
        cv2.polylines(frame, [np.rint(line).astype(np.int32)], False, YELLOW, thickness, cv2.LINE_AA)
    if command.path is not None:        # where the car plans to drive
        line = view.to_image(command.path, lane.horizon)
        cv2.polylines(frame, [np.rint(line).astype(np.int32)], False, CYAN, 3, cv2.LINE_AA)
    if command.target is not None:
        x, y = view.to_image([command.target], lane.horizon)[0]
        if abs(x) < 5000 and abs(y) < 5000:
            cv2.circle(frame, (int(x), int(y)), 8, CYAN, -1, cv2.LINE_AA)
    frame[:76, :330] = frame[:76, :330] // 3        # dark box behind the text
    cv2.putText(frame, f"Wheel: {command.wheel:.0f}%   Speed: {command.speed:.0f}%", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{command.state}, confidence {lane.confidence:.2f} ({lane.source})", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return frame


class Recorder:
    """Writes one video frame and one CSV row for every original frame."""

    def __init__(self, folder, name, fps, size, video=True):
        """video=False: only the CSV."""
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.video_path = Path(folder) / f"{name}_overlay.mp4"
        self.csv_path = Path(folder) / f"{name}.csv"
        self.file = open(self.csv_path, "w", newline="")
        self.rows = csv.writer(self.file)
        self.rows.writerow(["time", "frame", "wheel", "speed"])
        self.video = self._open_video(fps, size) if video else None

    def _open_video(self, fps, size):
        # H.264 plays on phones; Windows has a built-in encoder. Elsewhere use MPEG-4.
        video = cv2.VideoWriter(str(self.video_path), cv2.CAP_MSMF,
                                cv2.VideoWriter_fourcc(*"avc1"), fps, size)
        if not video.isOpened():
            print("No H.264 encoder found, saving as MPEG-4 (may not play on phones)")
            video = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not video.isOpened():
            raise OSError(f"Cannot write video: {self.video_path}")
        return video

    def add(self, time, number, command, frame):
        self.rows.writerow([f"{time:.3f}", number, f"{command.wheel:.1f}", f"{command.speed:.1f}"])
        if self.video is not None:
            self.video.write(frame)

    def close(self):
        if self.video is not None:
            self.video.release()
        self.file.close()
