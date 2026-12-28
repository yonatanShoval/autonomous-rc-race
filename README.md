# Autonomous Mini RC Car Race

University assignment (Ex4): a computer drives a mini RC car around a track
by itself, using only the video from the car's camera.

**Result: 4 laps in one minute, on two different boards, with the same command.**

| Board | 4 laps | Both views side by side | From the car | From above |
|---|---|---|---|---|
| Long board | 58.6 s | [**watch**](demo/long_board_side_by_side.mp4) | [car view](demo/long_board_car_view.mp4) | [top view](demo/long_board_top_view.mp4) |
| Wide board, sharp bends | 51.7 s | [**watch**](demo/wide_board_side_by_side.mp4) | [car view](demo/wide_board_car_view.mp4) | [top view](demo/wide_board_top_view.mp4) |

**Long board, all 4 laps, 4 times faster than real:**

![Long board: from the car and from above](demo/long_board_4x.gif)

**Wide board, all 4 laps, 4 times faster than real:**

![Wide board: from the car and from above](demo/wide_board_4x.gif)

The links in the table are the full videos in real speed. GitHub does not play them: press the download button there.

**The two boards:**

| Long board | Wide board, sharp bends |
|---|---|
| <img src="simulation/tracks/board2.png" alt="Long board from above" height="420"> | <img src="simulation/tracks/board3.png" alt="Wide board from above" height="420"> |

The lap number in the videos was added afterwards, counted from the recordings: the live lap counter
is turned off in the final version. The room behind the board is blurred to protect privacy.

The commands of both runs (time, frame, wheel, speed) are in
[long_board_commands.csv](demo/long_board_commands.csv) and
[wide_board_commands.csv](demo/wide_board_commands.csv).

## The problem

The car sends live first-person (FPV) video. The computer must find the lane in
each frame, decide how to steer and how fast to go, and send those commands back
to the car in real time. No human may help during the race.

- **Minimum to pass:** one full lap in under 1 minute without leaving the lane.
- **Race goal:** as many laps as possible in 1 minute without leaving the lane.

## Scope

**Included:** lane detection, the driving algorithm, a simulator, the connection to the real car, a phone app,
and recordings of every race.
**Not included:** a human driver during a race, and avoiding obstacles or other cars.

## How it works

For every video frame:

1. **Bird's-eye view.** The picture is turned into a view from above (`lane_detector.py`).
2. **Lane detection.** The dashed center line is followed. If it is missing, the solid edges are used.
3. **Delay compensation.** Video and steering arrive about 0.4 seconds late, so the program
   first computes where the car will be when the command arrives (`controller.py`).
4. **Pure pursuit.** The car steers toward a point on the line, a fixed distance ahead.
5. **Speed control.** The power comes from the wanted speed (feed-forward) and is corrected
   with the speed measured from the video (`speed_control.py`, `motion.py`).

**One program for different boards:** before the race the program measures the road width.
On a wider road it corrects all its distances and uses its own speeds. In a sharp left bend it
slows down, because this car turns less to the left than to the right.

## Run it

Windows, Python 3, connected to the Wi-Fi of the car:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.\both3.bat
```

1. Put the car on the dashed line, in the middle of a long straight part.
2. Wait until the video is smooth, and click the video window.
3. Press **Enter** to drive. **Space** stops the car, **Esc** quits.

The car stops by itself after 60 seconds. Every run is saved in `output/`: the original video,
the overlay video, a CSV file with one row per frame, and all the settings.

`car_config_137.json` holds the settings of our own car. Another car can need other values.

## Phone app

A web page to start, stop and watch the race. It runs the same driving code and the same settings as `both3.bat`.

```
.venv\Scripts\python.exe web_app.py
```

1. On the computer open http://localhost:8000. On a phone in the same Wi-Fi open the address that is printed.
2. Choose **Simulation** (the long board, no car needed) or **Real car**.
3. Wait for "Ready" and press **START**. **STOP** stops the car.

In the simulation you can also:

- **Drive by keyboard**: press START, then ↑ forward, ← → steer, ↓ backward, Space stops.
- **Record**, and then **Download video**. The recordings are also kept in `output/`.

`web_app.py` is the server and `web_page.html` is the page. 
**Real car mode** was tried on 28 Dec: one full run of 60 seconds, and then STOP stopped the car in 2 of 2 tries.
In an earlier run that day STOP did not work, so it is now sent in two ways, and the car also stops by itself when the
page is closed. Keep someone next to the car. For a race we use `both3.bat`.

## Simulation and tests

```
python simulation/fast_laps.py --tracks board2 --laps 4            laps in the simulator
python -m pytest                                            automatic tests
```

## Training and benchmark

There is no neural network. "Training" here means finding the best settings:

1. **Measure** the real car: turning circles, delay, and the power needed for each speed.
2. **Compare** settings in the simulator (`simulation/fast_laps.py`), and choose the best by hand.
3. **Check** them on the real car, look at the recordings, and repeat.

The benchmark is the same in the simulator and on the real car: full laps in 1 minute, and how many times
the car touches a line. On recorded videos, `evaluate.py` compares the lane center with frames marked by hand.

## Testing strategy

Each step must work before the next one: recorded videos, simulation, the real car slowly, full race runs.
The targets and the results are in the [SRS](docs/SRS.md#8-testing-summary).

## Conclusion

- The same program and the same command drove 4 laps in one minute on both boards.
- On the long board no line was touched. On the wide board the car touched the inner line once, for a moment.
- What helped most: compensating for the 0.4 s delay, a steady speed estimate, and slowing down only in
  sharp left bends.

## Known limits

- The battery changes the speed of the car. Drive with a full battery.
- On the wide board the car passes very close to the inner line of the sharp left bend.
- The simulated car is still worse than the real one in sharp bends, so the phone app simulates the long board only.

## More

- [Requirements (SRS)](docs/SRS.md)
- [Review of simulators](docs/simulation_review.md)
- [Lecturer's starting point for controlling the car](https://github.com/naomital/my-car-control)
