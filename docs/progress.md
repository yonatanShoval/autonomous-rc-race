# Progress: lane detection (Stage 1)

Updated 24 Dec 2026. Station 1 of 3 is **not finished**. This is a safe version.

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

## Results (quick mode: only the frames shortly before each label)

Error = distance from hand-marked dashes to the line, in % of road width.
"Wrong" = mean error above 20% although confidence is at least 0.5.

| Labels | Count | Confident | Median error | Mean error | Confident but wrong |
|---|---|---|---|---|---|
| Dark, tuning | 29 | 28 | 2.1% | 3.6% | 0 |
| Dark, random | 10 | 10 | 1.3% | 1.8% | 0 |
| Board, tuning | 26 | 24 | 1.3% | 2.8% | 0 |
| Board, random | 9 | 9 | 1.7% | 12.5% | 1 (video 5, frame 53) |

- Settings were chosen with the tuning labels. Random frames were drawn by a fixed seed.
- Labels are few, and measure dashes only. Edge positions are not measured yet.
- Two labeled frames have no visible dashes and are not scored: dark 544, and board
  video 5 frame 669 (car off its road, yet confidence is 0.62: a false alarm).
- Speed: 44-69 ms per frame with 3 videos in parallel, about 15-23 FPS. Target: 50 FPS.
- A full run of all frames with this version has not been done yet.

## What failed, and why

| Problem | Cause | Fix |
|---|---|---|
| Line left the road center near the car | Search compared lines that had advanced different distances, and dropped the right one early | All lines start level with the car; more candidates in the first steps |
| Road width calibrated to half its size | Guessing the width by score is fragile | Measure from the dashes to both edges |
| Board polarity was wrong | Bright strip between line and floor looked like a mark | Compare extremes with the road close to the car |
| Edge taken from the end of the board | Floor is dark, like the lines | Use the first limit outward (still fails sometimes) |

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
```

Labels are in `labels.json`: frame number, group, and dash middles in image pixels
(848x478). There is no program for viewing the overlay yet; that is station 2.

## Next steps

1. Find out why video 5 frame 53, a simple straight road, is confident but wrong.
2. Lower the confidence when the car is off its road (video 5 frame 669).
3. Run all frames, then show the same frames before/after and 10 random per track.
4. After approval: station 2. Then speed, up to 50 FPS.

Open questions for the staff are listed in the local CLAUDE.md. Also unclear: whether
"lane" means the whole road, whether to stop at crossings, whether stopping and
continuing alone is allowed, and what Speed 100% means.
