# Progress: lane detection (Stage 1)

Updated 24 Dec 2026. Station 1 of 3 is ready for review, with the known problems below.
Station 2 has not been started.

Stations: (1) bird's-eye view, marks, center line, edges, confidence;
(2) wheel, speed, overlay video, CSV; (3) measurements, recolored copies.

## How it works

`video_source.py` -> `lane_detector.py` -> (station 2: controller, output)

1. Bird's-eye view. The horizon is corrected every frame, because the car rocks.
2. Marks: pixels clearly lighter or darker than the road. The first frames decide which.
3. Small separate marks are dashes; everything else limits the road.
4. Beam search: grow many lines from the car forward, keep the best ones. Points for
   dashes and for edges half a road width away; penalty for crossing limits, bending,
   and leaving the previous line.
5. Confidence: share of the line supported by marks, lower when dashes lie beside it.

## Results

All frames, played in order:

| Video | Confident frames | Sudden jumps of the line | Unsure for 5+ frames in a row |
|---|---|---|---|
| Dark track (712 frames) | 92.8% | 33 | none |
| Board, video 5 (1501) | 92.5% | 8 | 144-169, 437-448, 743-748, 777-794, 848-854, 1426-1440 |
| Board, video 6 (595) | 95.5% | 3 | 287-294, 355-361 |

A jump = the near part of the line moved more than 25% of the road width between two
confident frames. Fast turning can also cause this; the jumps were not checked one by one.
Video 5 includes moments with a hand in view and the car leaving the board.

Hand-made labels. Error = distance from the marked dashes to the line, in % of road width.
"Wrong" = mean error above 20% although confidence is at least 0.5.

| Labels | Count | Confident | Median error | Mean error | Confident but wrong |
|---|---|---|---|---|---|
| Dark, tuning | 30 | 27 | 1.9% | 5.5% | 2 |
| Dark, random | 10 | 10 | 1.3% | 1.8% | 0 |
| Board, tuning (*) | 26 | 26 | 1.4% | 2.3% | 0 |
| Board, random (*) | 9 | 9 | 1.6% | 1.5% | 0 |

(*) Quick mode, just before a last small change to the width calibration. Videos 5 and 6
were measured again after it (15 labels, 0 wrong); videos 4, 7 and 8 were not.

Against the targets:

| Target | Dark | Board |
|---|---|---|
| Confident in at least 95% of frames | 92.8%, **not met** | 92.5% and 95.5%, partly |
| Median error up to 10% | met | met |
| Confident but wrong up to 2% | 2 of 40 = 5%, **not met** | 0 of 35, met |
| 50 FPS | about 31 when run alone, **not met** | about 21-25, three videos in parallel |

Limits of these numbers: few labels, dashes only, edges not measured. Random frames came
from a fixed seed, but board video 5 frame 53 was then used to find a bug, so it is no
longer independent. Frame 494 was added after we saw it fail.

## Known problems

1. **Dark 494:** the line follows the yellow stripes instead of the dashes, confidence 0.74.
2. **Dark 136:** strong rocking of the car, one edge only, error 38%, confidence 0.54.
3. **Car off its road, still confident:** video 5 frame 669 (0.60), video 6 frame 309 (0.69).
   There is no check yet that the car is on the road.
4. **The line can bend sideways below the nearest dash:** dark 330, slightly in 61 and 92.
   This matters for steering.
5. One edge alone gives confidence of about 0.6, above the 0.5 limit. Raising the limit would
   reject 136 and 669, but also good frames such as video 6 frame 284.

## What failed, and why

| Problem | Cause | Fix |
|---|---|---|
| Line left the road center near the car | Search compared lines that had advanced different distances, and dropped the right one early | All lines start level with the car; more candidates in the first steps |
| Road width calibrated to half its size | Guessing the width by score is fragile | Measure from the dashes to both edges |
| Board polarity was wrong | Bright strip between line and floor looked like a mark | Compare extremes with the road close to the car |
| Edge taken from the end of the board | Floor is dark, like the lines | Use the first limit outward, with a low threshold for thin lines |
| Video 5 never finished measuring the road width | Thin left edge was too weak in the half-size map | Lower threshold; no width-based penalties while calibrating |

## Decisions

- Yellow = center line. Later, cyan = target path when it differs.
- No detection: keep the last wheel and slow down; stop after 0.5 s (station 2, config).
- Accuracy before speed.
- Road width 11.4 cm in `config.json`: median measured on the simulation's track
  image, assuming the mat is 70 cm wide. Replace after measuring the real mat.
- Camera: same lens values as `simulation/config.toml` (focal 428, distortion 0.38).
  Our own fit to the video dashes gave a focal length of about 320-360, so they
  disagree. Horizon: 235 here, about 227 in the simulation. Not settled.

## Commands

Run from the project folder. The videos must be in `videos/`.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe evaluate.py --quick          (about 1 minute)
.venv\Scripts\python.exe evaluate.py --quick --list   (every labeled frame)
.venv\Scripts\python.exe evaluate.py                  (all frames, several minutes)
.venv\Scripts\python.exe evaluate.py --videos 2026110811251900 5 6   (all frames of these)
```

Labels are in `labels.json`: frame number, group, and dash middles in image pixels
(848x478). There is no program for viewing the overlay yet; that is station 2.
Sample images are in `output/station1_*_before_after.jpg` and `..._random.jpg` (local only).

## Next steps

1. Review of station 1 by the user.
2. Station 2, in a new session: `controller.py`, `output.py`, `main.py`. Keep the 0.5 s stop
   delay and separate left/right steering limits in `config.json`.
3. Fix known problems 1 and 4 early, because they affect steering directly.
4. Then speed, up to 50 FPS.

Open questions for the staff are listed in the local CLAUDE.md. Also unclear: whether
"lane" means the whole road, whether to stop at crossings, whether stopping and
continuing alone is allowed, and what Speed 100% means.
