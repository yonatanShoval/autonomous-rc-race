# First 2 hours with the car

Bring: laptop, charged car and spare battery, ruler or tape measure, masking tape, pen, phone with slow-motion video.

**Safety:** one person holds the laptop, one stays next to the car. **Space = STOP**, from any window. Nothing moves before **Enter**. Keep the wheels in the air until step 3 is finished.

Keys: Enter = allow driving, Up/Down = speed, Left/Right = wheel, 0 = straight, 1/2 = trim left/right, Esc = quit.

## 1. Connect (15 min)

- [ ] Turn on the car. Connect the laptop to the car's WiFi. There will be no internet, so turn off "connect automatically" for other networks.
- [ ] Run `ipconfig`. "Default Gateway" is usually the car. If it is not `172.16.11.1`, write the new address in `car_config.json`: `car_ip` and `video_url`.

## 2. See video (10 min)

- [ ] Run `.venv\Scripts\python.exe car_link.py`. Opening can take 10 seconds. Write the FPS: ______
- [ ] No picture? Try `video_url` in VLC (Media > Open Network Stream). If VLC fails too, the problem is the WiFi or the address. Close VLC before trying again.

## 3. Wheels in the air (20 min)

- [ ] Enter, then Right: the wheels turn **right**. If they turn left, swap `steering_full_left` and `steering_full_right`.
- [ ] Press Right up to 100%, then Left down to 0%. If the motor buzzes at the end, move that limit closer to 128.
- [ ] Press Up until the wheels turn. They must turn **forward**. If backward, use `throttle_lowest_moving` 127 and `throttle_full` 118.
- [ ] No movement at 100%? Quit, raise `throttle_full` by 4, and try again.
- [ ] Test every stop, each time with the wheels turning: Space / Esc / close the terminal window / turn off the laptop's WiFi.
- [ ] With WiFi off our STOP cannot arrive, so the car must stop by itself. Does it? ____ After how many seconds? ____ **If it does not stop, do not drive on the floor. Tell the team.**

## 4. Drive slowly on the floor (30 min)

- [ ] **Trim:** wheel 50%, drive about 2 m. If it drifts, press 1 or 2 until it goes straight. Write the number in `steering_center`.
- [ ] **Lowest speed:** from a stop, press Up one step at a time. Write the first "throttle" byte that moves the car, 3 times. Put the highest of the three in `throttle_lowest_moving`.
- [ ] **Top speed:** choose a `throttle_full` that is still easy to control. Use `max_speed_percent` to limit it more.

Do this before step 5. Restart `car_link.py` after every change in the file.

## 5. Turning circles (25 min)

Drive at the lowest speed, wheel 100% (right), then 0% (left). Mark the path of the **outer rear wheel** with tape on opposite sides of the circle.

Diameter = distance between the marks **minus** the distance between the two rear wheels.

| | Try 1 | Try 2 | Try 3 | Average |
|---|---|---|---|---|
| Left (cm) | | | | |
| Right (cm) | | | | |

## 6. Delay (20 min)

- [ ] **Video:** point the car at the yellow clock on the laptop screen. Take 5 phone photos that show both the real clock and the clock inside the video. Delay = difference. Middle value: ______ s
- [ ] **Control:** film the screen and the front wheels together in slow motion. Press Right. Count the phone frames from the change of "Wheel" on the screen until the wheels move. Delay = frames / phone FPS: ______ s

## Where to write each number

| Number | File | Name |
|---|---|---|
| Address, limits, trim, lowest and top speed | `car_config.json` | names as above |
| Turning circles | `config.json`, `controller` | `turning_diameter_left_cm`, `turning_diameter_right_cm` |
| Turning circles, again | `simulation/config.toml`, `[car_profiles.default]` | the same two names |
| Video delay, control delay | `simulation/config.toml`, `[delay]` | `video_s`, `command_s` |
| Rear axle to camera (cm) | `config.json` / `simulation/config.toml` | `camera_to_rear_axle_cm` / `forward_cm` |

In `simulation/config.toml`, also delete the word GUESS next to every number you measured.
