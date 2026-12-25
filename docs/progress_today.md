# Progress, 25.12.2026 (stopped at 12:50)

Branch `delay-compensation`, commit "WIP: lap memory, recovery and planned reverse".
Nothing here was tried on the real car yet. Run everything with `.venv\Scripts\python`.

## Done

| Part | Where | Setting (all off in config.json) | State |
|---|---|---|---|
| More power in sharp turns, more still when the car almost stands | controller.py | `use_turn_power` | works in the simulator |
| Real speed from the video, table when not reliable | motion.py | `use_live_speed` | works, within about 10% on most checked frames |
| Lap memory: place on the lap, corrections, speed for each place | lap_memory.py | `use_lap_memory` | unit tests pass, 4 laps NOT proven |
| Recovery when the road is lost | recovery.py | `use_recovery` | runs, starts too often in the simulator |
| Planned reverse before a bend that is too sharp | recovery.py | `use_planned_reverse` | NOT finished, see below |
| Curvature feed-forward | controller.py | `use_feed_forward` | no gain so far, leave off |
| Measuring the car from a recording | measure_run.py | - | works |
| `--method old / new / memory`, `--base`, `--seconds`, `--set`, clock, lap summary | race.py | - | works in rehearsal |

`--method memory` turns on: live speed, turn power, lap memory, recovery.
The planned reverse is still OFF there. For a trial add `--set use_planned_reverse=1`.
Each run saves `_settings.json` and `_laps.txt` next to the recording. Every run starts with an empty memory.

Backward driving uses new values in car_config.json, `throttle_reverse_lowest` 119 and
`throttle_reverse_full` 81. They are a GUESS (mirror of the forward values), never checked on a car.
With recovery on, the car CAN drive backward. SRS.md and README.md still say "no driving in reverse".

With turn power on, the extra power (up to 20%) comes on top of `--max-speed`.

## Measured: the two cars (measure_run.py)

| | Today's car (113206) | Yellow car (205029 / 205950) |
|---|---|---|
| Turning circle right, cm | 25.0 (27.6 at wheel 90-100) | 19.9 / 20.6 |
| Turning circle left, cm | 31.8 | 35.7 / 32.2 |
| Drives straight at Wheel | 48.5% | 49.6% / 48.4% |
| Delay | 0.35 s | 0.35 s |
| Speed 15%, straight | 4.1 cm/s (few samples) | 6.5 / 6.8 cm/s |
| Speed 20%, full wheel | 2.1 cm/s | 6.9 cm/s (few samples) |
| Speed 25%, straight | 8.1 cm/s | - |

These values are not written into the settings: today's settings stay the base.

Why it cuts inside: not because of the car, it turns right LESS sharply than the yellow one.
`delay_s` 0.4 is about right. The likely reason is the speed table: it says 12-24 cm/s at
Speed 20-25%, but in turns the car does about 2 cm/s. So the compensation moves the car 5-10 cm
ahead instead of about 1, and it turns too early. This follows from the measurements; the split
between car and method was NOT tested by a replay with the old and new settings.

## Simulator results

Few runs, one of each, and the code changed between them. `second_car` imitates today's car
(its loss of speed in turns is a guess).

- `new`, board1 forward, real_car, 12 cm/s: one lap 26.1 s, wheel out 2 times, max 3.2 cm.
- Memory with power, board1 reverse, real_car_worse: lap 1 47.8 s, wheel out 6 times, max 4.0 cm,
  9 recoveries, then stopped in lap 2. This is the only long memory run that finished. NOT good.
- The other long runs (4 laps, board_real, board) were stopped before they gave a result.
- Sharp corners of board1, `simulation/corners.py`, wheel out / max cm:

| Corner | Car | Without planned reverse | With, after the last fix |
|---|---|---|---|
| forward, 143 cm | real_car | 2 / 3.3 | 0 / 2.1 |
| forward, 143 cm | second_car | 1 / 7.9 | 2 / 6.2 |
| reverse, 207 cm | real_car | 2 / 4.4 | 1 / 2.1 |
| reverse, 207 cm | second_car | not run | 0 / 2.4, but 3 times back |

Before that fix the car went back 11-24 cm. Now it is about 6-10 cm for each reverse.
Without the reverse, second_car got stuck once at forward 30 cm, outside the line, after a recovery.

- Rehearsal of `--method memory` with the fake car (6.mp4 and today's recording): no errors, both
  before the last change to the reverse. A recorded video does not react, so it does not test driving.
- Time per frame there: detection 39-46 ms on average, control 5-7 ms. ABOVE the limit of 40 ms.
- Unit tests on the committed code: 60 run, 58 passed, 2 skipped (the unfinished delay tool, as before).
- evaluate.py was not run. lane_detector.py only passes one more picture on, detection did not change.

## Open requests

1. Planned reverse: finish, test at all sharp corners in both directions, turn it on in `--method memory`.
2. `python car_tools.py reverse`: about 10 cm backward, and measure it. NOT started. Also with --fake.
3. Then stop and give the commands for the real car.
4. Laps 1 to 4 on board1 (both directions, real_car and real_car_worse), board_real and board.
   Judge first by wheels over the line and max distance, then by time. First goal: a clean lap under 60 s.
5. Feed-forward compared at 7, 12 and 18 cm/s (only 12 was tried).
6. Less than 40 ms per frame.
7. After all that, the delay work: video_delay.py with other streams and decoder options, newest
   frame only, time of each part, recording and drawing apart from steering, sending at once,
   wheel smoothing, Windows advice (advice only), short stronger steering command. One change at a
   time, each with a setting, measured before and after, evaluate.py, and one table at the end.

## Exact next step

    .venv\Scripts\python simulation\corners.py

It takes more than 10 minutes. Look at the corners forward 143 cm and 85 cm with second_car, and at
recoveries that start while the road is only hidden for a moment (reverse, about 223 cm). Fix these,
turn on `use_planned_reverse` in `MEMORY` in race.py, then write `car_tools.py reverse`.
Do not use recovery or the reverse on the real car before the backward values were checked.
