# Autonomous Mini RC Car Race

University assignment (Ex4): a computer drives a mini RC car around a track
by itself, using only the video from the car's camera.

**Result: 4 laps in one minute, on two different boards, with the same command.**

| Board | 4 laps | Both views side by side | From the car | From above |
|---|---|---|---|---|
| Long board | 58.6 s | [**watch**](demo/long_board_side_by_side.mp4) | [car view](demo/long_board_car_view.mp4) | [top view](demo/long_board_top_view.mp4) |
| Wide board, sharp bends | 51.7 s | [**watch**](demo/wide_board_side_by_side.mp4) | [car view](demo/wide_board_car_view.mp4) | [top view](demo/wide_board_top_view.mp4) |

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

## Web app

A web page to start, stop and watch the car or a simulation from a browser: `app.py` and `page.html`.

```
python app.py
```

How it is built and how to use it: [docs/web_app.md](docs/web_app.md).

## Simulation and tests

```
python simulation/fast_laps.py --tracks board1 board2 --laps 4     laps in the simulator
python -m pytest                                            automatic tests
```

## Known limits

- The battery changes the speed of the car. Drive with a full battery.
- On the wide board the car passes very close to the inner line of the sharp left bend.
- The web app is a separate program with its own driving code. The results above are from `both3.bat`.

## More

- [Web app](docs/web_app.md)
- [Requirements (SRS)](docs/SRS.md)
- [Review of simulators](docs/simulation_review.md)
- [Lecturer's starting point for controlling the car](https://github.com/naomital/my-car-control)
