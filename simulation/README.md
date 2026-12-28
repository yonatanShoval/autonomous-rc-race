# FPV mini RC car simulator

Wheel % (50 = straight, above 50 = right) and Speed % go in, an FPV frame comes out.
Run everything from the project folder:

    .venv\Scripts\python.exe simulation\drive.py                   (drive with the keyboard, long board)
    .venv\Scripts\python.exe simulation\drive.py board3            (the wide board)
    .venv\Scripts\python.exe simulation\auto_drive.py board2 --show    (the car drives by itself)
    .venv\Scripts\python.exe simulation\fast_laps.py --tracks board2 --laps 4    (laps without pictures)
    .venv\Scripts\python.exe -m unittest discover simulation

| Track | What it is |
|---|---|
| board1 | the white board of 24-25.12, used for tuning and tests |
| board2 | the long race board |
| board3 | the wide race board with sharp bends |

Keys: Left/Right (or A/D) steer, Up/Down (or W/S) speed, Space stop, R restart, Q quit.

| File | Job |
|---|---|
| config.toml | all car, camera, delay and rule values; unmeasured ones are marked |
| car_model.py | position, heading, left/right turning limits, command delay |
| camera.py | the view from the car |
| track.py | laps, lap times, off-track, distance from the center line |
| simulator.py | joins them: `frame = sim.step(wheel, speed)` |
| drive.py | manual driving |
| auto_drive.py | lane detection and controller drive the car |
| fast_laps.py | the same without pictures, for comparing settings |

The boards were traced from photos.
