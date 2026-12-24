# Real car measurements, 24.12.2026 (white board #1)

From phone videos taken from above, and the race.py recordings. Lengths in cm.
The scale assumes 60 cm floor tiles and a 70 x 100 cm board.

| What | Value |
|---|---|
| Turning diameter at full steering, middle of the rear axle | right 21.5 (byte 230), left 28 |
| Left steering limit | mechanical: bytes 0 and 20 give the same circle |
| Straight ahead | about byte 122 (at 115 it still drifts left) |
| Distance between the rear wheel centers | 4 |
| Road width, line to line | 10.5 |
| Delay: wheel command until the turn is visible in the video | about 0.4 s |
| Real speed at Speed 15% (throttle byte 146) | about 7 cm/s |
| Real speed at Speed 20% (throttle byte 148) | about 12 cm/s |
| Real speed at Speed 30% (throttle byte 151) | 30-44 cm/s |
| Lap length (dashed line) | 314 |

The battery changes the speed, so the speeds are approximate.

## Autonomous runs, clockwise, look_ahead_cm 14

| Run | Lap times (s) | Result |
|---|---|---|
| race_20261224_205029 | 50, 31 | lap 1 at 5-15% inside; lap 2 left the road after the speed went to 20% |
| 21:02, constant 15% | 46, about 52 | then left the road in the right U-turn, outer side |

Error pattern, the same in every lap: the car runs wide on the OUTER side.
Right turns: 2-3.7 cm left of the dashes. Left bend: 3-4 cm right of the dashes.
Straight: 0.5-1.4 cm left. A wheel is on the line from about 3 cm.
Worst places, in board cm (x, y) with tracks/board1.npy: (65, 18), (40, 62), (45, 96).
