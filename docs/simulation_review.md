# Technical review: simulations for the FPV mini RC car

Assignment To Do, item 3. Written 24 Dec 2026.

**Recommendation: build a small custom Python simulator** that renders the FPV view from a top-view photo of the track. It is the only option here that shows the real track, fits our laptop, and can realistically work by Friday evening (25 Dec).

## What the simulator must do

- Look like the real video: 848x478, about 25 FPS, wide view from a few centimeters above the track.
- Use our track (printed, about 100 x 70 cm, to be measured), and swap it easily if the race track changes.
- Accept Wheel % and Speed %, and return a frame, like the real car.
- Model the wide turning circle (about 25 cm), different left and right limits, and video/control delay.
- Run on our laptop: Windows 10, Core i3-1005G1, 8 GB RAM, Intel UHD graphics, about 8-10 GB free disk.

## Comparison

| | Custom Python | DonkeyCar sim | Webots | Gazebo | CARLA |
|---|---|---|---|---|---|
| **Similarity to our video** | High for the track, low for the room | Medium: RC-style, but other tracks | Medium-high after modeling | Medium after modeling | Low: full-size cars and cities |
| **Setup on Windows** (estimate) | About 1 day of coding | 1-2 hours, plus the track | 1-2 days with the track and car | 2+ days; Windows support is experimental [4] | Not practical here |
| **Disk space** | Under 0.2 GB | 225 MB zip [1] | 266 MB installer [2], more once installed | Several GB (estimate) | About 20 GB [5] |
| **Custom track** | Very easy: replace one image | Import exists, but we found no format documentation [1] | Good: image on a flat floor | Good: image on a flat floor | Hard |
| **Control API** | Our own Python function | Python (Gym) | Python | Python or messages | Python |
| **Wide turning circle** | Direct parameter, separate left/right | Fixed 16° maximum [3]; we can only limit it further | Configurable car model | Configurable car model | Configurable, full-size cars |
| **Latency** | Built-in delay queue | Add in our code | Add in our code | Add in our code | Add in our code |
| **Main risk** | We write and check the physics | Track does not match | Intel graphics not recommended [2] | Installation problems | Needs 6-8 GB GPU memory [5] |

## Why the custom simulator

1. **The track is flat.** One perspective transform of the top-view photo gives a geometrically correct view of its lines, so no 3D engine is needed.
2. **It tests what matters in the race.** Turning circle, steering limits, speed and delay are plain numbers that we can measure on the car and enter.
3. **It fits the project.** It needs only Python, NumPy and OpenCV, and can replace the video source without changing lane detection or the controller.
4. **It is simple for other students.** No large download and no graphics card.

## How it would work

`Wheel %, Speed % -> delay -> car model (position, heading) -> camera view of the track photo -> frame -> lane detection`

- **Car model:** a bicycle model with a minimum turning radius for each side. If 25 cm is the circle's diameter, the radius is about 12.5 cm; this must be measured.
- **Realism:** real room images above the horizon, plus lens distortion, blur, noise and brightness changes.
- **Score:** laps in 1 minute, times off the track, and distance from the lane center. The simulator knows the true position, so these are exact.

**Limits:** no wheel slip, bumps or camera shake, and the room background is not true 3D. Success in the simulator does not prove success on the real car. Before relying on it, compare its frames with real ones and match the turning circle and delay to measurements.

**Minimum for Friday evening:** a straight, corrected track photo, a drivable FPV view, turning limits and delay, then one full lap by our controller. Realism effects come after that.

**Fallback:** the DonkeyCar simulator. It installs quickly and can demonstrate the control loop, but on a track that is not ours.

## Sources

Checked 24 Dec 2026. Nothing was installed or tested. Similarity ratings and items marked "estimate" are our judgment.

1. DonkeyCar simulator [releases](https://github.com/tawnkramer/gym-donkeycar/releases) (v25.10.06)
2. Webots [releases](https://github.com/cyberbotics/webots/releases) (R2027a) and [system requirements](https://github.com/cyberbotics/webots/blob/master/docs/guide/system-requirements.md)
3. DonkeyCar [simulator documentation](https://docs.donkeycar.com/guide/deep_learning/simulator/)
4. Gazebo [Windows installation](https://gazebosim.org/docs/ionic/install_windows/)
5. CARLA 0.9.x [quick start](https://carla.readthedocs.io/en/latest/start_quickstart/); the Unreal Engine 5 version [needs about 130 GB](https://carla-ue5.readthedocs.io/en/latest/start_quickstart/)
