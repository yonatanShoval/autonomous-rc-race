"""Camera and actuator interfaces for the autonomous RC car system.

These interfaces define the contract between the perception/control logic and
the hardware/simulation adapters. The same perception and controller code must
work with any implementation of CameraSource and ActuatorSink, whether
simulated or physical.

Image contract (shared by all CameraSource implementations):
- NumPy ndarray
- Shape: (height, width, 3)
- Color space: BGR (OpenCV convention)
- dtype: uint8
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class CameraFrame:
    """A single camera frame with associated metadata.

    Metadata describes capture timing and source identification. It does NOT
    include simulator ground-truth vehicle position, heading, or lane geometry.
    Ground truth may be used only for evaluation, never as controller input.
    """

    image: object  # numpy.ndarray, shape (H, W, 3), BGR, uint8 (or None if dropped)
    frame_index: int
    timestamp_seconds: Optional[float]
    source_name: str
    frame_valid: bool = True
    fault_active: str = "NONE"


class CameraSource(ABC):
    """Abstract source of camera frames.

    Implementations:
    - SimCameraSource: renders an approximate FPV image from the simulated vehicle.
    - RecordedVideoCameraSource: decodes frames from a real MP4 video file.
    - PhysicalCameraSource (future): reads from a physical camera device.
    """

    @abstractmethod
    def capture(self) -> CameraFrame:
        """Capture and return the next camera frame.

        Returns:
            CameraFrame containing the image and metadata.

        Raises:
            EOFError: if the source is exhausted and not configured to loop.
            RuntimeError: if the underlying device or stream fails.
        """

    @abstractmethod
    def fps(self) -> Optional[float]:
        """Return the source frame rate in frames per second, or unknown."""

    @abstractmethod
    def frame_count(self) -> Optional[int]:
        """Return the total number of frames, or unknown for live sources."""

    @abstractmethod
    def source_name(self) -> str:
        """Return a human-readable identifier for this source."""

    @abstractmethod
    def close(self) -> None:
        """Release any underlying capture resources."""

    @abstractmethod
    def __enter__(self) -> "CameraSource":
        ...

    @abstractmethod
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        ...


class ActuatorSink(ABC):
    """Abstract sink for steering and throttle commands.

    Implementations:
    - SimActuatorSink: forwards commands to the simulated vehicle model.
    - PhysicalActuatorSink (future): drives a real steering servo and motor.
    """

    @abstractmethod
    def send_command(self, steer: float, throttle: float) -> None:
        """Send a steering and throttle command.

        Args:
            steer: steering command in [-1.0, 1.0]. Negative = right,
                   positive = left (consistent with Vehicle steer convention).
            throttle: throttle command in [0.0, 1.0]. No reverse.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any underlying actuator resources."""