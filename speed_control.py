"""Keeps the REAL speed of the car at a target in cm/s, by changing the motor power (Speed %).

Power: the same Speed % gives a different speed for every car, battery and wheel angle.
So compare the speed measured in the video with the speed that the table `speed_points`
promises for the power that was sent (at the same time, so the delay does not matter).
Their ratio, separately for straight driving and for sharp turns, corrects the table.

Target: high on straight road, low in bends, and falling early enough before a bend:
  v^2 = v_bend^2 + 2 * brake * (distance to the bend - distance driven during the delay)
"""
import numpy as np


class SpeedControl:
    def __init__(self, cfg):
        self.cfg = cfg
        speeds = np.array(cfg["speed_points"], float)
        self.percent, self.cm_s = speeds.T
        self.scale = 1.0            # Up / Down: for both target speeds together
        self.new_run()

    def new_run(self):
        self.ratio = [1.0, 1.0]     # real speed / speed of the table: [straight, sharp turn]
        self.expected = 0.0         # what the table promises now, in the picture
        self.power, self.target = 0.0, 0.0
        self.quiet = 0.0            # seconds after a drive backward, nothing is learned from them
        self.trim = self.cfg.get("feed_trim_start", 0.0)             # only for use_power_feed_forward: slow correction in %
        self.turned = 0.0           # radians since the start, to know the first bend

    def targets(self):
        """(cm/s on straight road, cm/s in a sharp bend)."""
        cfg = self.cfg
        straight, bend = cfg["target_straight_cm_s"], cfg["target_bend_cm_s"]
        if abs(self.turned) < 1.0:
            straight, bend = min(straight, cfg["first_straight_cm_s"]), min(bend, cfg["first_bend_cm_s"])
        return min(straight * self.scale, cfg["target_most_cm_s"]), min(bend * self.scale, cfg["target_most_cm_s"])

    def for_road(self, away, bends, factor, speed, seen_end=True):
        """Target speed: away = cm along the road from the car, bends = curvature there,
        factor = from the lap memory. seen_end: nothing is known after the last point."""
        cfg = self.cfg
        straight, bend = self.targets()
        share = np.clip((np.abs(bends) - cfg["bend_from"]) / (cfg["bend_full"] - cfg["bend_from"]), 0, 1)
        # This car turns less to the left, so a sharp left bend can have its own, lower speed
        left = min(cfg.get("target_bend_left_cm_s", 0) * self.scale or bend, bend)
        slow = np.where(np.asarray(bends) < 0, left, bend)
        allowed = np.minimum((straight + (slow - straight) * share) * factor, cfg["target_most_cm_s"])
        if seen_end:                # after what is seen a bend can begin
            allowed = np.append(allowed, min(bend * 1.2, straight))
            away = np.append(away, away[-1] + 1)
        free = np.maximum(away - speed * cfg["delay_s"], 0)
        return float(np.sqrt(allowed ** 2 + 2 * cfg["brake_cm_s2"] * free).min())

    def measure(self, real, sent, sharp, step):
        """real: cm/s from the video or None. sent: Speed % that this picture shows.
        sharp: 0 = straight wheel, 1 = full wheel. step: seconds since the last picture."""
        cfg = self.cfg
        promised = float(np.interp(max(sent, 0), self.percent, self.cm_s))
        self.expected += (promised - self.expected) * (1 - np.exp(-step / cfg["power_lag_s"]))
        self.quiet = 0.8 if sent < 0 else max(self.quiet - step, 0.0)
        if real is None or self.expected < 3 or sent <= 0 or self.quiet > 0:
            return
        ratio = np.clip(real / self.expected, cfg["power_ratio_min"], cfg["power_ratio_max"])
        # Standing although it has power: learn faster
        change = (1 - np.exp(-step / (cfg["power_learn_s"] * (0.3 if ratio < 0.4 else 1.0))))
        for i, weight in enumerate((1 - sharp, sharp)):
            self.ratio[i] += change * weight * (ratio - self.ratio[i])

    def drive(self, target, real, sharp, step, most, turn=0.0):
        """Speed % for this target. most: the highest allowed power. turn: 0 = straight wheel, 1 = full."""
        cfg = self.cfg
        self.target = target
        if cfg.get("use_power_feed_forward"):
            return self._feed_forward(target, real, turn, step, most)
        ratio = self.ratio[0] * (1 - sharp) + self.ratio[1] * sharp
        power = float(np.interp(target / ratio, self.cm_s, self.percent))
        if real is not None and real > 1.35 * target + 1:
            power *= cfg["power_too_fast"]              # much too fast: less power for a moment
        self.power = min(max(power, cfg["power_lowest"]), self.power + cfg["power_up_per_s"] * step, most)
        return self.power

    def _feed_forward(self, target, real, turn, step, most):
        """The power that this target needs, known before the car slows down or runs away:
        a turned wheel brakes the car, so add power at once with the wheel, and take it away
        at once when the wheel goes back. The measured speed only corrects what is left:
        a small part at once, and a slow part (trim) that also learns the battery and the car."""
        cfg = self.cfg
        power = float(np.interp(target, [v for _, v in cfg["feed_points"]], [p for p, _ in cfg["feed_points"]]))
        power += cfg["feed_turn_percent"] * min(turn / 0.6, 1.0) + self.trim
        if real is not None and self.quiet <= 0:
            error = target - real
            # It speaks of the past: learn less while it still changes a lot
            limit = cfg["feed_trim_most"]
            if real < 1 and self.trim > limit / 2:      # it is held by something: do not collect more
                error = min(error, 0.0)
            self.trim = float(np.clip(self.trim + cfg["feed_trim_gain"] * float(np.clip(error, -10, 6)) * step, -limit, limit))
            power += float(np.clip(cfg["feed_gain" if error > 0 else "feed_gain_fast"] * error, -cfg["feed_less_most"], cfg["feed_more_most"]))
        elif self.trim > 0:         # the speed is not known: slowly back, so that it cannot run away
            self.trim -= self.trim * min(cfg["feed_forget_per_s"] * step, 1.0)
        # up slowly (no jump when the wheel goes back), down at once
        self.power = float(min(max(power, cfg["feed_lowest"]), self.power + cfg["feed_up_per_s"] * step, most))
        return self.power
