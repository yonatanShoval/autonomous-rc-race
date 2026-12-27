"""Perception interfaces and data contracts.

All perception modules receive ONLY a CameraFrame (BGR uint8 image + timing
metadata) and must NEVER access simulator ground truth (vehicle position,
heading, track centerline, or lateral distance).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from sim.interfaces import CameraFrame

# Centerline construction classification (status-derived, not per-sample provenance).
CENTERLINE_UNAVAILABLE = 0
CENTERLINE_BOTH_LINES = 1
CENTERLINE_SINGLE_BOUNDARY = 2
CENTERLINE_DASH_ONLY = 3


@dataclass
class LanePerception:
    """Output of a lane/path perception module for a single camera frame.

    Sign conventions (consistent with sim.vehicle and sim.interfaces):
    - lateral_error_norm > 0: estimated lane center is LEFT of image center
      (controller should steer LEFT, i.e., positive steer command).
    - heading_error_rad > 0: lane ahead angles LEFT relative to camera axis.
    - curvature_est > 0: path curves LEFT ahead.
    """

    valid: bool
    confidence: float                                 # [0.0, 1.0]
    status: str                                       # BOTH_LINES | LEFT_ONLY | RIGHT_ONLY | DASHED_ONLY | LOST
    lateral_error_norm: float                         # [-1.0, +1.0], + = steer left
    heading_error_rad: float                          # rad, + = lane leans left
    curvature_est: float                              # dimensionless signed curvature proxy
    lookahead_pt: Optional[Tuple[int, int]] = None    # (u, v) target pixel
    path_points_px: List[Tuple[int, int]] = field(default_factory=list)
    left_edge_px: List[Tuple[int, int]] = field(default_factory=list)
    right_edge_px: List[Tuple[int, int]] = field(default_factory=list)
    dashed_points_px: List[Tuple[int, int]] = field(default_factory=list)
    dashed_detected: bool = False
    roi_top_y: int = 0
    mask: Optional[np.ndarray] = None                 # single-channel uint8 debug mask
    processing_ms: float = 0.0
    frame_index: int = 0
    source_name: str = ""
    detected_lane_width_norm: float = 1.0  # observed width / expected width (~1.0 nominal)
    temporal_stability: float = 1.0        # [0.0, 1.0] frame-to-frame smoothness
    frame_age_s: float = 0.0               # seconds since last valid capture
    frame_status: str = "OK"               # OK | MISSING_FRAME | NO_DETECTION
    uncertainty: float = 0.0               # [0.0, 1.0] explicit perception uncertainty
    corridor_width_px: float = 0.0         # estimated pixel width of drivable corridor at lookahead
    left_edge_observed_count: int = 0      # scan rows where left boundary was directly detected
    right_edge_observed_count: int = 0     # scan rows where right boundary was directly detected
    left_edge_y_extended_count: int = 0    # y_eval samples where left boundary x is extended from right (left y-range shorter than right)
    right_edge_y_extended_count: int = 0   # y_eval samples where right boundary x is extended from left (right y-range shorter than left)
    # Centerline provenance contract (S20): status-derived classification, dash participation, temporal prior use.
    centerline_source: int = CENTERLINE_UNAVAILABLE            # 0=UNAVAILABLE, 1=BOTH_LINES, 2=SINGLE_BOUNDARY, 3=DASH_ONLY
    dash_affected_centerline: bool = False                     # True only when dash geometry participates in centerline construction
    temporal_candidate_prior_used: bool = False                # True only when temporal candidate-selection prior actually selected a candidate
    # Backward-compatible read-only aliases for legacy field names
    @property
    def left_edge_reconstructed_count(self) -> int:
        return self.left_edge_y_extended_count

    @property
    def right_edge_reconstructed_count(self) -> int:
        return self.right_edge_y_extended_count


class LaneDetector(ABC):
    """Abstract lane/path detector operating strictly on CameraFrame images."""

    @abstractmethod
    def detect(self, frame: CameraFrame) -> LanePerception:
        """Process a single BGR camera frame and estimate visible lane/path."""

    def reset(self) -> None:
        """Reset any temporal tracking state (e.g., on simulation reset)."""
