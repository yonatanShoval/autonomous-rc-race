"""Recorded video camera source using OpenCV.

Decodes frames directly from an MP4 video file without extracting JPEGs.
Implements the CameraSource interface so the same perception code can process
frames from recorded real FPV video or from a simulated camera.

Image contract: NumPy ndarray, shape (H, W, 3), BGR color space, dtype uint8.
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from sim.interfaces import CameraFrame, CameraSource


class RecordedVideoCameraSource(CameraSource):
    """Reads camera frames from a recorded MP4 video file.

    Uses OpenCV cv2.VideoCapture to decode frames directly from the source
    video. No JPEG extraction is performed. Frame rate, duration, and frame
    count are reported per-video and are not assumed to be uniform across
    different videos.
    """

    def __init__(
        self,
        video_path: str,
        loop: bool = False,
    ) -> None:
        """Open a recorded video file as a camera source.

        Args:
            video_path: Path to the MP4 video file.
            loop: If True, restart from the beginning when EOF is reached.
                  If False (default), capture() raises EOFError at EOF.

        Raises:
            FileNotFoundError: if the video file does not exist.
            RuntimeError: if the video cannot be opened or has no video stream.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        self._video_path = video_path
        self._loop = loop
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_index = 0
        self._opened = False

        self._open()

    def _open(self) -> None:
        self._cap = cv2.VideoCapture(self._video_path)
        if self._cap is None or not self._cap.isOpened():
            self._cap = None
            raise RuntimeError(
                f"Could not open video file: {self._video_path}"
            )
        self._opened = True
        self._frame_index = 0

    def capture(self) -> CameraFrame:
        """Return the next frame from the video.

        Advances the internal frame index by one. At EOF:
        - If loop=True, restarts from frame 0.
        - If loop=False, raises EOFError.

        Returns:
            CameraFrame with image, frame_index, timestamp, and source_name.

        Raises:
            EOFError: if at end of video and loop is disabled.
            RuntimeError: if frame decoding fails.
        """
        if self._cap is None or not self._opened:
            raise RuntimeError("Video capture is not open")

        ret, frame = self._cap.read()
        if not ret:
            # End of stream
            if self._loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._frame_index = 0
                ret, frame = self._cap.read()
                if not ret:
                    raise RuntimeError(
                        f"Could not decode frame after loop restart: {self._video_path}"
                    )
            else:
                raise EOFError(
                    f"End of video reached: {self._video_path}"
                )

        if frame is None or frame.size == 0:
            raise RuntimeError(
                f"Decoded empty frame at index {self._frame_index}: {self._video_path}"
            )

        # OpenCV returns BGR uint8, shape (H, W, 3) — matches image contract
        frame_index = self._frame_index
        timestamp = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        self._frame_index += 1

        return CameraFrame(
            image=frame,
            frame_index=frame_index,
            timestamp_seconds=timestamp,
            source_name=os.path.basename(self._video_path),
        )

    def fps(self) -> Optional[float]:
        """Return the video frame rate in FPS, or None if unavailable."""
        if self._cap is None or not self._opened:
            return None
        val = self._cap.get(cv2.CAP_PROP_FPS)
        if val is None or val <= 0:
            return None
        return float(val)

    def frame_count(self) -> Optional[int]:
        """Return the total frame count, or None if unavailable."""
        if self._cap is None or not self._opened:
            return None
        val = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if val is None or val <= 0:
            return None
        return int(val)

    def source_name(self) -> str:
        return os.path.basename(self._video_path)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._opened = False

    def __enter__(self) -> "RecordedVideoCameraSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def video_path(self) -> str:
        return self._video_path