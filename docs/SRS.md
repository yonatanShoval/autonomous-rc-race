# Software Requirements Specification (SRS)

Autonomous mini RC car, Ex4. Version 2, 28 Dec 2026.

## 1. Purpose

A mini RC car sends live video from its front camera (FPV). Our software finds the lane in each frame and sends steering and speed commands back, with no human help. This document says what the software must do and how we check it.

**Pass:** one full lap in under 1 minute without leaving the track.
**Race goal:** as many laps as possible in 1 minute.

## 2. Scope and users

**Included:** lane detection, a controller, a simulator, the connection to the real car, a simple web app for a phone, and recordings of every race.

**Not included:** human control during a race, and avoiding obstacles or other cars.

| User | Needs |
|---|---|
| Student, not only from computer science | Start and use the system easily |
| Our team | Test, tune and compare results |
| Lecturer and teaching assistants | See a live demo and check the recordings |

## 3. How to read the requirements

**Source**

- **A** = required by the assignment. G = guideline, R = requirement, T = To Do item. For example, A-T6 is To Do item 6.
- **Own** = our decision.
- **Proposed** = our suggestion for how to meet an assignment requirement, until the staff answers.

**Status on 28 Dec 2026**

- **Done** = built and checked.
- **Partly** = works, but a target or a part is missing.
- **Untested** = code is written, but there are no recorded results yet.
- **Not done** = not built yet.

## 4. Functional requirements

### Required by the assignment

| ID | The system must | Source | How it is tested | Status |
|---|---|---|---|---|
| FR-1 | Find the lane center in the car's video and mark it in yellow | A-G2a, T6 | Compare with hand-marked frames; watch the overlay video | Done: marked in yellow in every race video |
| FR-2 | Compute Wheel % and Speed % and show them on the frame. Wheel 50 = straight, above 50 = right | A-G2a, T6 | Watch the overlay on left turns, right turns and straight parts | Done: shown in every race video |
| FR-3 | Provide a simulation as close as possible to the real video and car | A-G2b, T4 | Automatic tests; compare its frames and turning circle with the real car | Partly: the steering, delay and motor were measured on the real car, the simulator is still harder than reality on sharp bends |
| FR-4 | Drive in the simulation with our controller | A-G2b, T5 | At least one full clean lap in under 1 minute | Done on the long board: 4 clean laps in about 1 minute. On the wide board not always clean |
| FR-5 | Drive the real car with no human in the loop | A-G4 | Full lap with nobody touching the controls | Done: nobody touches the controls after Enter |
| FR-6 | Complete at least one lap in under 1 minute without leaving the track | A-G1 | Timed laps in simulation, then on the real track | Done: 4 laps in 1 minute on two boards (28 Dec). On the wide board the car touched the inner line once, for a moment |
| FR-7 | Record each race: original video, overlay video, and a CSV with time, frame, wheel and speed, one row per original frame | A-T9 | Number of CSV rows = number of video frames | Done: original video, overlay video and CSV for every race |
| FR-8 | Offer a simple web app that works on a phone. One page with Start, Stop, the live overlay image, Wheel, Speed and lap time. Stop always works | A-R2; page content is Proposed | A student who does not know the project uses it without help; press Stop in every state, also while driving | Partly: `web_app.py` runs the final driving code in the simulation and with a fake car, not tried on the real car. No lap time, laps are counted in the simulation only |
| FR-13 | Tune the driving settings automatically (the training mechanism). The simulator runs many laps with different look-ahead distance, speed and speed in turns, and keeps the best settings | A-T7; method is Proposed | Benchmark: laps in 1 minute, clean laps and mean distance from the center, in fixed test conditions that were not used for tuning | Partly: many settings are compared in the simulator (simulation/fast_laps.py) and chosen by hand |

### Our own decisions

| ID | The system must | Source | How it is tested | Status |
|---|---|---|---|---|
| FR-9 | Follow the dashed center line. If it is missing, use both edges, or one edge and the road width | Own | Hand-marked frames where dashes are missing | Partly: errors in some frames |
| FR-10 | Work without fixed colors, by finding marks lighter or darker than the road | Own | Dark track and white board; then recolored copies of one video | Partly: recolored copies not done |
| FR-11 | Give a confidence value for each frame | Own | Count frames that are confident but wrong | Partly |
| FR-12 | Keep separate steering limits for left and right | Own | Simulator tests; measure both circles on the car | Partly: real car not measured |

## 5. Non-functional requirements

| ID | Requirement | Source | How it is tested | Status |
|---|---|---|---|---|
| NFR-1 | **Real time:** process frames at least as fast as they arrive, about 25 per second | A-G2a; the number is ours | Measure FPS on our laptop | Partly: about 20-22 FPS while racing, the video sends 25 |
| NFR-2 | **Speed target:** 50 FPS, to leave time for video and control delay | Own | Same as NFR-1 | Not met |
| NFR-3 | **Accuracy:** confident in at least 95% of frames, median error up to 10% of the road width, confident but wrong in up to 2% | Own | `evaluate.py` with hand-marked frames | Partly, see section 8 |
| NFR-4 | **Safety, lane lost:** keep the last steering and slow down; stop after 0.5 seconds | Own | Video with the lane hidden; then the real car at low speed | Untested |
| NFR-5 | **Safety, video lost or program closed:** send stop to the car | Own | Disconnect the video, and close the program, while driving slowly | Done: the car stops when the video is lost |
| NFR-6 | **Simplicity:** easy for any student to install and use | A-G5, R2 | A new student follows the README and succeeds | Partly: instructions are in the README, not tried by a new student |
| NFR-7 | **Few parts:** Python, OpenCV and NumPy, no neural network, no graphics card | Own | Install on a clean computer from `requirements.txt` | Partly: clean install not checked |
| NFR-8 | **Easy to change:** the track may change, so settings are in config files, and video source, detection, controller and output are separate | A-G1 for the track; the design is ours | Same detector and controller run on video, simulation and car | Partly: recorded video only |

## 6. Interfaces

`Video source -> lane detection -> controller -> output`

| Interface | Details | Status |
|---|---|---|
| Recorded video | MP4 file, frames of 848x478 | Done |
| Simulator | Wheel % and Speed % in, one video frame out | Done |
| Car video | RTSP network stream, as in the lecturer's example code | Done |
| Car control | UDP packets with steering and throttle, as in the lecturer's example code, which sends 20 per second | Done |
| Output files | Overlay MP4, and CSV with `time, frame, wheel, speed` | Untested |
| Phone web app | One web page: Start, Stop, live overlay image, Wheel, Speed, lap time (Proposed) | Partly: `web_app.py` and `web_page.html` |

## 7. Assumptions and open questions

If an assumption is wrong, the requirements beside it change.

| Assumption for now | Affects | Who can confirm |
|---|---|---|
| The race is on the printed dark track, about 100 x 70 cm | FR-1, FR-6 | Staff, then measure |
| We drive in the direction of the arrows | FR-6 | Staff |
| The car may cross the dashed line, but not the solid edges | FR-6, FR-9 | Staff |
| One wheel outside counts as leaving the track (temporary, strict choice) | FR-6 | Staff |
| The car may stop and continue by itself during a race | NFR-4 | Staff |
| The turning circle is 18 cm in our settings; another group reported about 25 cm | FR-3, FR-12 | Measure our car |
| Video and control delay is about 0.15 seconds in the simulator | FR-3, NFR-2 | Measure our car |

Two more points wait for the staff: whether our phone page (FR-8) is enough, and whether automatic parameter tuning (FR-13) counts as the "training mechanism" when there is no neural network. Until then, we follow our proposals.

## 8. Testing summary

We test in four steps, and each step must work before the next one:

1. **Recorded video:** hand-marked frames, all frames in order, and recolored copies.
2. **Simulation:** laps in 1 minute, times off the track, and distance from the center.
3. **Real car, slowly:** steering limits, delay and safety stop.
4. **Race runs:** full speed, timed and recorded.

**Race results on the real car (28 Dec 2026, `both3.bat`)**

| Board | Laps in 1 minute | Time for 4 laps | Inside the lines |
|---|---|---|---|
| Long board | 4 | 58.6 s | Yes, checked in the video from above every half second |
| Wide board, sharp bends | 4 | 51.7 s | Touched the inner line once, for a moment, in lap 2 |

The videos and the commands of both runs are in the `demo` folder.

**Results so far, step 1 only (24 Dec 2026)**

| Measure | Target | Dark track | White board |
|---|---|---|---|
| Confident frames | at least 95% | 92.8% | 92.5% and 95.5% (two videos) |
| Median error | up to 10% of road width | 1.3-1.9% | 1.4-1.6% |
| Confident but wrong | up to 2% | 2 of 40 frames (5%) | 0 of 35 frames |

These numbers come from a small set of 75 hand-marked frames, and most of them were also used for tuning. The error was measured on the dashes only, not on the edges. The code has changed since, so we will measure again.

Known problems and details are in [progress.md](progress.md). The choice of simulator is explained in [simulation_review.md](simulation_review.md).
