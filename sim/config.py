"""Simulation configuration constants (SI units).

All lengths in meters, times in seconds, angles in radians, speeds in m/s.
Values marked "reported" come from prior research and are NOT physically
verified on this specific vehicle. Values marked "display" are for
visualization only and do not represent verified physical dimensions.
Camera parameters marked "unknown" have not been measured and must not be
treated as calibrated.
"""

import math

# --- Fixed physics timestep ---
PHYSICS_DT = 1.0 / 120.0      # 120 Hz fixed physics step
RENDER_FPS_CAP = 60           # render cap, independent of physics

# --- Vehicle physical parameters (MEASURED in S13b hardware report) ---
WHEELBASE_M = 0.044           # MEASURED (4.4 cm, S13b)
MAX_STEER_DEG = 19.0          # MEASURED (19 deg -> ~13 cm min turning radius, S13b)
MAX_STEER_RAD = math.radians(MAX_STEER_DEG)

# --- Vehicle display dimensions (visual only; NOT verified physical) ---
VEHICLE_DISPLAY_LENGTH_M = 0.06   # visual marker length only
VEHICLE_DISPLAY_WIDTH_M = 0.035   # visual marker width only

# --- Longitudinal dynamics (provisional tuning) ---
MAX_SPEED_MPS = 2.5
THROTTLE_ACCEL_MPS2 = 2.0
BRAKE_ACCEL_MPS2 = 4.0
DRAG_COEFF = 0.5              # linear drag coefficient (1/s)

# --- Steering return (center spring) ---
STEER_RETURN_RATE_RAD_S = 6.0  # rad/s toward center when no steer input

# --- Track parameters (generic stadium track, M1 placeholder) ---
TRACK_WIDTH_M = 0.10          # lane width; configurable within 0.09-0.15 m
TRACK_STRAIGHT_LEN_M = 2.0    # meters
TRACK_CURVE_RADIUS_M = 1.0    # centerline curve radius, meters
TRACK_SAMPLES_PER_CURVE = 60

# --- Board #1 track parameters (physical track reconstruction, Stage A) ---
# All lengths in meters.
#
# EVIDENCE STATUS LEGEND:
#   MEASURED     = directly measured on the Ex4 physical Board #1 track (none yet)
#   ESTIMATED    = approximated from photographs / FPV video (not directly measured)
#   PROVISIONAL  = placeholder value pending physical measurement
#   S13b_REPORTED= from S13b hardware report; applicability to Ex4 Board #1 unconfirmed
#
# No value in this section should be treated as a measured physical dimension
# until verified against the actual Board #1 track.

# Lane width: S13b reports 9-15 cm (typically 10 cm) for their track.
# Rectified demo2.mp4 estimate suggests ~14-15% of board height (~0.10-0.11 m
# for a ~0.72 m tall board). Still NOT physically tape-measured.
BOARD1_LANE_WIDTH_M = 0.105         # ESTIMATED / PROVISIONAL (pending measurement)

# Overall board dimensions: ESTIMATED proportions from demo2.mp4 (right edge
# partially cropped; no physical ruler in frame). Do NOT treat as measured.
BOARD1_LENGTH_M = 1.10              # ESTIMATED / PROVISIONAL — board length (x axis)
BOARD1_WIDTH_M = 0.72               # ESTIMATED / PROVISIONAL — board width (y axis)

# Centerline inset from board edge: ESTIMATED from rectified demo2.mp4 frame
# (top centerline ~0.09*height, left centerline ~0.095*length).
BOARD1_INSET_M = 0.085              # ESTIMATED / PROVISIONAL

# Corner radius: PROVISIONAL (sized to satisfy R >= reported R_min=0.128 m for
# wheelbase=0.044 m, max_steer=19 deg; actual corner radius in demo2 may differ
# if real max steer angle exceeds the reported 19 deg).
BOARD1_CORNER_RADIUS_M = 0.13       # PROVISIONAL (not physically measured)

# Deep central Omega/U-shaped S-curve parameters (reconstructed from demo2.mp4,
# which clearly shows a ~90 deg entry turn, short stem, ~180 deg horseshoe arch
# intruding past mid-board, short stem, and ~90 deg exit turn back onto the
# bottom straight — NOT a shallow 30 deg wiggle).
BOARD1_S_CURVE_RADIUS_M = 0.135     # ESTIMATED / PROVISIONAL — 180 deg arch radius
BOARD1_S_CURVE_ENTRY_RADIUS_M = 0.13  # ESTIMATED / PROVISIONAL — 90 deg entry/exit radius
BOARD1_S_CURVE_STEM_LEN_M = 0.04    # ESTIMATED / PROVISIONAL — vertical stem height
BOARD1_S_CURVE_OFFSET_X_M = 0.07    # ESTIMATED / PROVISIONAL — shift right of board center
# Legacy optional fields retained for backward compatibility with older callers.
BOARD1_S_CURVE_SWEEP_DEG = 90.0     # ESTIMATED (entry/exit sweep of Omega curve)
BOARD1_S_CURVE_CONNECT_M = 0.04     # alias for stem length

# Visual stripe/marking proportions on Board #1 (ESTIMATED from demo2.mp4).
BOARD1_BOUNDARY_LINE_WIDTH_M = 0.008  # ESTIMATED (~8 mm dark tape/marker)
BOARD1_DASH_LENGTH_M = 0.035          # ESTIMATED
BOARD1_DASH_GAP_M = 0.035             # ESTIMATED
BOARD1_DASH_WIDTH_M = 0.006           # ESTIMATED

# Sampling density for centerline polyline approximation.
BOARD1_SAMPLES_PER_STRAIGHT = 30    # tuning parameter
BOARD1_SAMPLES_PER_ARC = 48         # tuning parameter

# --- Camera parameters (MEASURED / ESTIMATED from S13b still1 calibration) ---
# Horizon measured at ~0.534*H -> ~2.4 deg upward pitch (-2.4 deg downward).
# Pinhole HFOV ~95 deg (~113 deg effective with strong barrel distortion).
CAMERA_FOV_DEG = 95.0           # MEASURED pinhole HFOV (S13b)
CAMERA_PITCH_DEG = -2.4         # MEASURED upward tilt 2.4 deg -> -2.4 deg down (S13b)
CAMERA_HEIGHT_M = 0.032         # MEASURED 3.2 cm above ground (S13b)
CAMERA_FORWARD_OFFSET_M = 0.036 # MEASURED 3.6 cm forward of rear axle (S13b)

# Simulated camera rendering resolution (matches demo1.mp4 / demo2.mp4 / 4-6.mp4)
CAMERA_IMAGE_W = 848            # configurable
CAMERA_IMAGE_H = 478            # configurable

# --- Default latency simulation (S13b p50 ~168 ms, p95 ~196 ms; 0.0 disables) ---
DEFAULT_CAMERA_LATENCY_S = 0.0  # set e.g. 0.170 to emulate S13b p50 wireless FPV lag

# --- Recorded video source defaults ---
RECORDED_VIDEO_DIR = None       # set by caller; no default hardcoded
RECORDED_EOF_LOOP = False       # stop at EOF by default

# --- Rendering ---
TRACK_SCALE = 150.0           # pixels per meter
WINDOW_W = 960
WINDOW_H = 640
BG_COLOR = (30, 30, 30)