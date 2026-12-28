# Web Application (SIM / MOCK / REAL)

## Architecture clarification

The web application was initially developed and validated using the simulator
from the source Ex4 project. The directory `sim/` in this repository contains
that original simulator integration (UnifiedSimulator, SimEngineBridge, camera,
physics, and tracks).

The destination repository already contains a separate existing simulator under
`simulation/` (simulator.py, car_model.py, camera.py, track.py, auto_drive.py,
etc.). These are two distinct simulators.

**This has NOT yet been integrated.**

The web application's Engine, camera input, simulation control, telemetry, and
vehicle interfaces have NOT yet been adapted to the destination repository's
simulator. Adapting the web application to the `simulation/` simulator is a
planned integration task and has not been completed or validated.
# Web Application (SIM / MOCK / REAL)

This repository also contains a friend-based web application for autonomous RC
car operation. It is served from `app.py` with `page.html` as the frontend.

## Architecture

One coherent backend (`engine.py`) ties together:

- **Brain** — steering only: `HisBrain` (ClassicalLaneDetector + PurePursuitController)
  or `SimpleBrain` (built-in middle-line follower).
- **Speed control** — dynamic throttle/brake from target vs current speed.
- **Engine** — ties source, brain, speed control, actuator, and recording together.

## Web application architecture (using the source Ex4 simulator)

One coherent backend (`engine.py`) ties together:

- **Brain** — steering only: `HisBrain` (ClassicalLaneDetector +
  PurePursuitController) or `SimpleBrain` (built-in middle-line follower).
- **Speed control** — dynamic throttle/brake from target vs current speed.
- **Engine** — ties source, brain, speed control, actuator, and recording together.
- **Simulator** — `UnifiedSimulator` via `SimEngineBridge` (realistic kinematic
  bicycle physics, FPV camera projection, track geometry) from the source
  Ex4 project.
- **Camera/Brain pipeline** — same pipeline used for SIM and REAL modes.
- **No ground-truth leakage** — Brains never access simulator position/heading.
- **Simulator** — `UnifiedSimulator` via `SimEngineBridge` (realistic kinematic
  bicycle physics, FPV camera projection, track geometry).
- **Camera/Brain pipeline** — same pipeline used for SIM and REAL modes.
- **No ground-truth leakage** — Brains never access simulator position/heading.



## User-facing modes (web application)

| Mode | Description |
|------|-------------|
| **SIM** | Drives using the source Ex4 simulator (`UnifiedSimulator` via `SimEngineBridge`). Camera → Brain → control pipeline identical to REAL. Not yet adapted to the `simulation/` directory simulator. |
| **MOCK** | No camera, no actuation. `MockCarLink` returns synthetic blank frames; commands are accepted but never sent to hardware. Safe for testing the web UI without a car. |
| **REAL** | Connects to the physical RC car via UDP drive packets + RTSP camera. Hardware remains disarmed — no physical driving commands are sent. |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yonatanShoval/autonomous-rc-race.git
cd autonomous-rc-race
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Launch

### Web application

```bash
python app.py
```

The server listens on `http://localhost:8000`. Open this URL in a browser.

### Standalone lane detection on recorded video

```bash
python main.py videos/6.mp4 --show
```

### Destination repository's existing simulator

```bash
# From the repository root:
python simulation/drive.py board
python simulation/auto_drive.py board_real --show
python -m unittest discover simulation
```

See `simulation/README.md` for details on the destination repository's simulator.


## Using the web application

1. Open `http://localhost:8000` in a browser.
2. Select **Mode** (SIM, MOCK, or REAL).
3. Select **Track** (SIM only: board1, oval, technical, scurve, narrow).
4. Select **Brain** (HisBrain or SimpleBrain).
5. Set **Throttle** (default 138, range 128-150).
6. Click **Connect** — for SIM/MOCK, source is `sim`; for REAL, source is `car`.
7. Click **Start** — the Brain begins driving.
8. Monitor telemetry: speed (m/s), target speed (m/s), steer, throttle (%),
   laps, off-track events, line detection status.
9. Click **Stop** to end driving, or **Disconnect** to end the session.

### Telemetry fields

| Field | Meaning |
|-------|---------|
| Speed m/s | Actual measured vehicle speed from the simulator/car |
| Target m/s | Target speed set by the speed planner |
| Steer | Steering command [-1, 1], +1 = left |
| Throttle | Throttle command as % (0-100%) |
| Laps | Completed lap count |
| Off-Track | Off-track event count |
| Line | VALID or LOST — whether lane detection is working |
| Mode | Current operating mode (SIM/MOCK/REAL) |

## Testing

### Automated tests

Run the existing test suite:

```bash
python -m pytest test_car_link.py test_controller.py test_race_tools.py -v
```

### Web application SIM test

To verify SIM mode through the website:

1. Start the server: `python app.py`
2. Configure SIM: `POST /config` with `{"mode": "SIM", "track_name": "board1", "brain": "his", "throttle": 138, "line": "white", "record": false}`
3. Connect: `POST /connect` with `{"source": "sim"}`
4. Start: `POST /start`
5. Monitor: `GET /status` returns telemetry (speed, throttle, steer, laps, off, line_ok)

## Current limitations and known issues

### Simulator integration

The web application's `sim/` integration belongs to the source Ex4 project's
simulator. It has NOT yet been adapted to or tested with the destination
repository's `simulation/` simulator.

### Perception reliability

The `ClassicalLaneDetector` achieves approximately 9.89% valid perception on
the Board #1 track in standalone testing (using the source Ex4 simulator).
This means lane detection frequently fails on curves, causing the car to stop.
Both HisBrain and SimpleBrain are affected.

### Driving performance (website SIM mode, 60-second test, source Ex4 simulator)

| Brain | Avg speed | Max speed | Driving time | Line OK | Laps |
|-------|-----------|-----------|--------------|---------|------|
| HisBrain | ~0.05 m/s | ~0.22 m/s | ~33% | ~67% | 0 |
| SimpleBrain | ~0.06 m/s | ~0.90 m/s | ~7% | ~7% | 0 |

**Neither brain completes a lap on Board #1.** The car accelerates properly on
straights but loses the line on curves and stops.

### REAL hardware

REAL hardware operation has **not been validated** and must **not** be
considered ready for physical driving. No physical motor or steering commands
are sent during development and testing.

### Speed display

The web UI shows `Speed m/s` (actual vehicle speed) and `Target m/s`
(planned target speed). These are physical speed values in meters per second,
not percentages. The older `Speed %` display (throttle percentage) is shown as
the Throttle telemetry field.

## Repository contents

### Web application (this addition)

| File | Purpose |
|------|---------|
| `app.py` | HTTP web server (SIM/MOCK/REAL modes) |
| `page.html` | Browser frontend with telemetry and controls |
| `engine.py` | Engine: source → Brain → speed control → actuator |
| `brain.py` | HisBrain and SimpleBrain adapters |
| `car.py` | CarLink (REAL), MockCarLink (MOCK), packet builder |
| `finder.py` | Car discovery on the network |
| `minisim.py` | Basic simulator (fallback, not used in web SIM mode) |
| `sim/` | Source Ex4 simulator integration: UnifiedSimulator, camera, physics, tracks |
| `control/` | PurePursuitController (steering) |
| `perception/` | ClassicalLaneDetector (lane detection, zero ground truth) |
| `planning/` | Adaptive speed planning, local path, calibration |

### Destination repository's existing simulator (preserved, separate)

Located under `simulation/`: simulator.py, car_model.py, camera.py, track.py,
auto_drive.py, drive.py, build_tracks.py, config.toml, test_simulation.py,
tracks/. NOT integrated with the web application.

### Existing project (preserved)

| File | Purpose |
|------|---------|
| `main.py` | Lane detection on recorded video |
| `controller.py` | Pure pursuit controller for recorded video |
| `lane_detector.py` | Lane detector for recorded video |
| `video_source.py` | Video file reader |
| `output.py` | Overlay drawing and CSV recording |
| `car_link.py` | Real car connection (UDP + RTSP) |
| `fake_car.py` | Fake car for rehearsal and testing |
| `config.json`, `car_config.json` | Configuration files |

## License

University course project (Ex4).

### Standalone lane detection on recorded video

```bash
python main.py videos/6.mp4 --show
```

### Standalone realistic simulator (headless)

```bash
python -m sim.run --headless --duration 60 --track board1
```
| **MOCK** | No camera, no actuation. `MockCarLink` returns synthetic blank frames; commands are accepted but never sent to hardware. Safe for testing the web UI without a car. |
| **REAL** | Connects to the physical RC car via UDP drive packets + RTSP camera. **Hardware remains disarmed during all work — no physical driving commands are sent.** |