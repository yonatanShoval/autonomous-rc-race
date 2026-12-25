# Second car, first run on board #1 (25.12.2026)

Recording: output/race_20261225_113206. Clockwise, Speed 15%, steering_center 118,
throttle_lowest_moving 137, look_ahead_cm 10, delay compensation and offset learning on,
inner side and path planning off. Measured from a phone video taken from above.

About 2.5 laps without driving off the board. Lap time 35.6 s.
Offset in cm from the dashes, positive = right. All right turns are now cut on the INNER side
(the yellow car ran wide on the outer side), and the same errors repeat every lap:

| Place on the board (x, y) | Offset |
|---|---|
| (57, 80) to (55, 87), first right turn after the left bend | +5 to +7 |
| (53, 11) to (58, 19), start of the right U-turn | +4 to +5 |
| (48, 72), exit of the left bend | +7 |
| (5, 54), long straight | -2.5 |

In the right U-turn, from (58, 19) to (49, 30), the car crawls: about 2 cm/s for 12-15 s,
with the wheel almost fully right. Elsewhere it drives 7-15 cm/s.
A wheel is on the line from about 3 cm.

Probable reason: this car turns right sharper than config.json says. Not measured yet.

measure_run_draft.py is a rough script that measures the real forward speed and turning rate
of the car from the ground in its own video. It worked well on race_20261224_191443.
