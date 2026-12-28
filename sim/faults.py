"""Deterministic camera fault injection for robustness testing (WP2).

Supports configurable, seed-reproducible camera faults:
- Single dropped frames (frame_valid=False, image=None)
- Consecutive burst dropped frames
- Black frames
- Corrupted / scrambled frames
- Variable camera latency / jitter
- Directional motion blur
- Gaussian sensor noise
- Overexposure & underexposure
- Partial visual obstruction (lens smudge / tape / hand occlusion)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class FaultConfig:
    name: str = "NONE"
    seed: int = 12345
    drop_prob: float = 0.0             # probability of a single dropped frame
    burst_drop_prob: float = 0.0       # probability of starting a consecutive drop burst
    burst_len: int = 3                 # frames dropped per burst
    black_prob: float = 0.0            # probability of a pure black frame
    corrupt_prob: float = 0.0          # probability of a corrupted/noisy frame
    motion_blur_px: int = 0            # horizontal/diagonal motion blur kernel size
    extra_noise_std: float = 0.0       # additive Gaussian noise
    exposure_scale: float = 1.0        # >1 overexposed, <1 underexposed
    exposure_bias: float = 0.0         # additive brightness offset
    gradual_light_amp: float = 0.0     # sinusoidal brightness drift amplitude (0..60)
    occlusion_frac: float = 0.0        # [0..0.6] bottom/side patch obstruction
    latency_ms: float = 0.0            # base extra latency (ms)
    latency_jitter_ms: float = 0.0     # random per-frame jitter (ms)

    def severity_label(self) -> str:
        if self.name == "NONE":
            return "NONE"
        parts = [self.name]
        if self.drop_prob > 0:
            parts.append(f"drop={int(self.drop_prob*100)}%")
        if self.burst_drop_prob > 0:
            parts.append(f"burst={self.burst_len}f")
        if self.black_prob > 0:
            parts.append(f"blk={int(self.black_prob*100)}%")
        if self.corrupt_prob > 0:
            parts.append(f"corrupt={int(self.corrupt_prob*100)}%")
        if self.motion_blur_px > 1:
            parts.append(f"blur={self.motion_blur_px}px")
        if self.exposure_scale != 1.0 or self.exposure_bias != 0.0:
            parts.append(f"exp={self.exposure_scale:.1f}x")
        if self.occlusion_frac > 0:
            parts.append(f"occ={int(self.occlusion_frac*100)}%")
        if self.latency_ms > 0:
            parts.append(f"lag={int(self.latency_ms)}ms")
        return " ".join(parts)


FAULT_PRESETS = {
    "NONE": FaultConfig(name="NONE"),
    "SINGLE_DROP": FaultConfig(name="SINGLE_DROP", drop_prob=0.12),
    "BURST_DROP": FaultConfig(name="BURST_DROP", burst_drop_prob=0.04, burst_len=4),
    "LONG_BURST_DROP": FaultConfig(name="LONG_BURST_DROP", burst_drop_prob=0.03, burst_len=8),
    "BLACK_OUTAGE": FaultConfig(name="BLACK_OUTAGE", black_prob=0.08),
    "CORRUPT_FRAME": FaultConfig(name="CORRUPT_FRAME", corrupt_prob=0.10),
    "LATENCY_170MS": FaultConfig(name="LATENCY_170MS", latency_ms=170.0, latency_jitter_ms=25.0),
    "VARIABLE_LATENCY": FaultConfig(name="VARIABLE_LATENCY", latency_ms=130.0, latency_jitter_ms=55.0),
    "MOTION_BLUR": FaultConfig(name="MOTION_BLUR", motion_blur_px=15, extra_noise_std=6.0),
    "OVEREXPOSED": FaultConfig(name="OVEREXPOSED", exposure_scale=1.45, exposure_bias=55.0),
    "UNDEREXPOSED": FaultConfig(name="UNDEREXPOSED", exposure_scale=0.38, exposure_bias=-25.0),
    "GRADUAL_LIGHTING": FaultConfig(name="GRADUAL_LIGHTING", gradual_light_amp=45.0),
    "OCCLUSION": FaultConfig(name="OCCLUSION", occlusion_frac=0.34),
    "COMBINED_FAULT": FaultConfig(
        name="COMBINED_FAULT",
        drop_prob=0.05,
        motion_blur_px=9,
        extra_noise_std=6.0,
        gradual_light_amp=30.0,
        latency_ms=100.0,
        latency_jitter_ms=20.0,
    ),
}


class CameraFaultInjector:
    """Deterministic fault injector operating on rendered BGR camera images."""

    def __init__(self, config: Optional[FaultConfig] = None) -> None:
        self.config = config or FaultConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self._burst_remaining = 0
        self._frame_counter = 0

    def reset(self, config: Optional[FaultConfig] = None) -> None:
        if config is not None:
            self.config = config
        self._rng = np.random.default_rng(self.config.seed)
        self._burst_remaining = 0
        self._frame_counter = 0

    def effective_latency_s(self, base_latency_s: float) -> float:
        lag_ms = max(base_latency_s * 1000.0, self.config.latency_ms)
        if self.config.latency_jitter_ms > 0.0:
            lag_ms += float(self._rng.uniform(-self.config.latency_jitter_ms, self.config.latency_jitter_ms))
        return max(0.0, lag_ms / 1000.0)

    def apply(self, image_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], bool, str]:
        """Apply configured fault to a frame.

        Returns:
            (image_or_None, frame_valid, active_fault_label)
        """
        cfg = self.config
        if cfg.name == "NONE" and cfg.drop_prob == 0.0 and cfg.burst_drop_prob == 0.0:
            return image_bgr, True, "NONE"

        if self._burst_remaining > 0:
            self._burst_remaining -= 1
            return None, False, f"DROPPED_BURST({self._burst_remaining + 1})"

        if cfg.burst_drop_prob > 0.0 and self._rng.random() < cfg.burst_drop_prob:
            self._burst_remaining = max(0, cfg.burst_len - 1)
            return None, False, f"DROPPED_BURST({cfg.burst_len})"

        if cfg.drop_prob > 0.0 and self._rng.random() < cfg.drop_prob:
            return None, False, "DROPPED_SINGLE"

        if cfg.black_prob > 0.0 and self._rng.random() < cfg.black_prob:
            return np.zeros_like(image_bgr), False, "BLACK_FRAME"

        if cfg.corrupt_prob > 0.0 and self._rng.random() < cfg.corrupt_prob:
            corrupt = self._rng.integers(0, 256, size=image_bgr.shape, dtype=np.uint8)
            return corrupt, False, "CORRUPT_FRAME"

        out = image_bgr.copy()
        h, w = out.shape[:2]
        self._frame_counter += 1

        # Exposure shift (over/underexposure) + optional gradual lighting drift
        grad_bias = 0.0
        if cfg.gradual_light_amp > 0.0:
            import math
            grad_bias = cfg.gradual_light_amp * math.sin(self._frame_counter * 0.05)

        if abs(cfg.exposure_scale - 1.0) > 1e-3 or abs(cfg.exposure_bias + grad_bias) > 1e-3:
            out = np.clip(
                out.astype(np.float32) * cfg.exposure_scale + cfg.exposure_bias + grad_bias,
                0.0,
                255.0,
            ).astype(np.uint8)

        # Directional motion blur
        if cfg.motion_blur_px > 1:
            k = int(cfg.motion_blur_px)
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            out = cv2.filter2D(out, -1, kernel)

        # Additive sensor noise
        if cfg.extra_noise_std > 0.0:
            noise = self._rng.normal(0.0, cfg.extra_noise_std, out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

        # Partial visual obstruction (opaque dark/textured patch on lower ROI)
        if cfg.occlusion_frac > 0.0:
            occ_w = max(16, int(round(w * min(0.6, cfg.occlusion_frac))))
            occ_h = max(16, int(round(h * 0.24)))
            x0 = int(w * 0.08)
            y0 = int(h * 0.58)
            cv2.rectangle(out, (x0, y0), (min(w - 1, x0 + occ_w), min(h - 1, y0 + occ_h)), (22, 24, 28), -1)

        return out, True, cfg.severity_label()
