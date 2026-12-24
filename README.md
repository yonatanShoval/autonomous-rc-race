# Autonomous Mini RC Car Race

University assignment (Ex4): a computer drives a mini RC car around a track
by itself, using only the video from the car's camera.

## The problem

The car sends live first-person (FPV) video. The computer must find the lane in
each frame, decide how to steer and how fast to go, and send those commands back
to the car in real time. No human may help during the race.

## The goal

- **Minimum to pass:** one full lap in under 1 minute without leaving the lane.
- **Race goal:** as many laps as possible in 1 minute without leaving the lane.

The track may change, so the solution should not depend on one specific track.

## Project scope

**Included**

1. **Lane detection on recorded video:** mark the lane center in yellow and show
   the required controls on each frame.
2. **Simulation:** find or build one that is as close as possible to the real car
   and its video, and drive in it with the same control method.
3. **Real car:** drive autonomously from the live video.
4. **Simple web app:** usable from a smartphone, by any student.
5. **Testing and benchmark:** in simulation and on real videos.
6. **Race recordings:** original video, overlay video, and a CSV file with time,
   frame, wheel and speed at the original frame rate.

**Not included**

- Driving in reverse.
- Human control during a race.

## Controls

| Control | Meaning |
|---------|---------|
| Wheel % | 50 is straight ahead, above 50 is right, below 50 is left |
| Speed % | How fast the car should drive forward |

## Status

The repository is set up. Lane detection on recorded video is the next stage.

## Resources

- [Lecturer's starting point for controlling the car](https://github.com/naomital/my-car-control)

The videos are not stored in this repository because of their size.
