# Changes for the semifinal, 27.12.2026

Run: `.venv\Scripts\python race.py --method memory --max-speed 30`
All settings are in config.json (`controller`) and car_config.json. Not driven on the real car yet.

| Part | Where | Setting |
|---|---|---|
| End of the lap: 65 cm of driving direction, one full turn, same place | lap_memory.py | `use_lap_memory` |
| Target speeds in cm/s, the power follows the measured speed | speed_control.py | `use_speed_control`, `target_straight_cm_s`, `target_bend_cm_s` |
| Real turning circles learned while driving | turning_circle.py | `use_circle_learning` |
| Planned reverse: one quick move, always turns the front into the next bend | recovery.py | `use_planned_reverse` |
| Steering in its own thread, overlay video made after the drive | race.py, live.py | `steer_apart`, `overlay_later` |
| A command is sent at once | car_link.py | `send_at_once` |
| Video modes (default: as before) | car_link.py, video_delay.py | `video_mode` |
| Wide lines through bends. Made it worse in the simulator, OFF | lap_memory.py | `use_racing_line` |
| Driving by the remembered road when it is hidden. Not proven, OFF | controller.py | `blind_drive_cm` |

## Found in race_20261225_124219

- First corner: at Speed 15% the car drove 13-19 cm/s, the table said 7. Then a planned reverse
  turned the wheel fully LEFT while the car still rolled about 8 cm into a RIGHT corner.
- Laps: the program compared a short part (straight, corner, straight) that exists more than once.
  Replay now: one full lap of 304-316 cm (true: 314), and the second one ends about 8 cm early.
- Reverse at 162.1 s was a recovery, and it chose the side by the distance from the line.
  At 113.1 s the plan was allowed to choose a straight wheel. Both now use the next bend.
- Learned circles from this recording: right 24.9-27.8, left 33.3-36.7 cm (from above: 27 and 32).

## Limits

- The left bend of board1 needs a circle of about 29 cm even with the full road width.
  The car makes 32. So a clean lap without a reverse there is not possible for this car.
- The U-turns of the printed track have a circle of about 11 cm. In the simulator the car does
  not finish a lap there, with the old code too.
- Simulator: simulation/fast_laps.py. Its motor and its reverse are partly a guess.
