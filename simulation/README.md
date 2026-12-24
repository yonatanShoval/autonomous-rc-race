# FPV mini RC car simulator

Wheel % (50 = straight, above 50 = right) and Speed % go in, an FPV frame comes out.
It is not connected to lane detection yet. Run everything from the project folder:

    .venv\Scripts\python.exe simulation\drive.py          (printed track)
    .venv\Scripts\python.exe simulation\drive.py board    (white board)
    .venv\Scripts\python.exe simulation\build_tracks.py   (only after changing a track size)
    .venv\Scripts\python.exe -m unittest discover simulation

Keys: Left/Right (or A/D) steer, Up/Down (or W/S) speed, Space stop, R restart, Q quit.

| File | Job |
|---|---|
| config.toml | all car, camera, delay and rule values; unmeasured ones are marked |
| build_tracks.py | makes the straight top-view image and exact geometry of each track |
| car_model.py | position, heading, left/right turning limits, command delay |
| camera.py | the view from the car |
| track.py | laps, lap times, off-track, distance from the center line |
| simulator.py | joins them: `frame = sim.step(wheel, speed)` |
| drive.py | manual driving |
