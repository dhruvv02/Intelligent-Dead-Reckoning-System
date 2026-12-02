"""Changes to the v10 system, kept here so the v10 file stays as it was. Call install() once before using it.

1. Guarded compass vote: if the gyro heading and the likely road disagree for 5 s, a clean compass may overrule the road.
2. Stop detector self-check: before each outage, compare it with recent GPS. On a phone unlike the training ones
   the detector can claim "stopped" while the car is moving, which cuts the distance. If it does, it is switched off
   for that outage.
3. Gyro axis from gravity before a phone's gyro is calibrated, if the gyro's main axis agrees with gravity (install_gravity_yaw).
4. Own-car stop detector: where the generic one fails its check, a small one learns from this drive's recent GPS stops
   instead of leaving the outage with no stop detection at all (install_own_stop).
5. Good anchor: phones keep reporting positions after losing satellites, with accuracy getting steadily worse. Dead
   reckoning therefore starts from the last fix with good reported accuracy, not the latest fix (install_good_anchor).
6. Models that depend on the drive's GPS (regime_trees.py) are told about the drive when a run starts (install()).
"""
import copy

import numpy as np

import config  # noqa: F401  sets the import path
import idr_all_in_one_new as legacy

AXIS_AGREEMENT = 0.9                       # the gyro's main axis and gravity must agree this well (cosine)
GPS_GATE_PAIRS = 10                        # gravity is also accepted if it follows GPS turns, over this many pairs of fixes
GPS_GATE_TURN_RAD = 0.1                    # with at least this much turning in total
GPS_GATE_CORR = 0.7
GPS_GATE_SLOPE = (0.6, 1.4)
GRAVITY_BIAS_PAIRS = 30                    # a bias needs this many pairs of fixes
GRAVITY_BIAS_SIGMAS = 3.0                  # and must be this many standard errors from zero, or it counts as no bias
STOP_CHECK_HISTORY_S = 600                 # look at the last 10 minutes of GPS
STOP_CHECK_MIN_SECONDS = 60                # with at least this much moving time
STOP_CHECK_MOVING = 3.0                    # m/s: GPS says the car is moving
STOP_CHECK_FALSE_LIMIT = 0.05              # more false stops than this share: do not trust the detector


def stop_detector_ok(run, row, threshold):
    """False if the detector has been saying "stopped" while GPS shows the car moving."""
    fixes = run.fixes[(run.fixes < row) & (run.fixes >= row - STOP_CHECK_HISTORY_S * legacy.HZ)]
    seconds = np.unique(fixes // legacy.HZ)
    seconds = seconds[seconds < len(run.ai["p_stop"])]
    moving = seconds[run.d["gps_speed"].values[seconds * legacy.HZ] > STOP_CHECK_MOVING]
    if len(moving) < STOP_CHECK_MIN_SECONDS:
        return True
    return float(np.mean(run.ai["p_stop"][moving] > threshold)) <= STOP_CHECK_FALSE_LIMIT


STOP_BIAS_MIN_ROWS = 30                    # 3 s stopped, at 10 Hz
STOP_BIAS_GPS = 0.2                        # m/s: GPS says stopped
STOP_BIAS_SPREAD = 0.02                    # rad/s: gyro quiet, so the car has finished rocking
STOP_BIAS_MAX_AGE_S = 600                  # only stops this recent count


def install_stop_bias():
    """Experiment: while the car is stopped, the gyro's reading is its bias. Replaces the bias from GPS turns when recent stops give a clean reading."""
    if hasattr(legacy, "_plain_stop_calibrate"):
        return
    legacy._plain_stop_calibrate = legacy.calibrate

    def calibrate(drive, fixes, gyro_cum, mag_smooth, upto_row, gyro_history_s=600, compass_history_s=1200, gyro_prior=None):
        gyro, compass = legacy._plain_stop_calibrate(drive, fixes, gyro_cum, mag_smooth, upto_row, gyro_history_s, compass_history_s, gyro_prior)
        if gyro.ok:
            first = max(upto_row - min(gyro_history_s, STOP_BIAS_MAX_AGE_S) * legacy.HZ, 0)
            rows = np.arange(first, upto_row)[drive["gps_speed"].values[first:upto_row] < STOP_BIAS_GPS]
            if len(rows) >= STOP_BIAS_MIN_ROWS:
                rate = drive[["gx", "gy", "gz"]].values[rows] @ gyro.k
                if np.nanstd(rate) < STOP_BIAS_SPREAD:
                    gyro.bias = -float(np.nanmedian(rate))
        return gyro, compass

    legacy.calibrate = calibrate


def install_carry_forward():
    """The map filter answers once a second, and its answer was held still in between, up to 27 m behind at 110 km/h. Carries it forward instead."""
    legacy.MAP_CARRY_FORWARD = True


def install(compass=True, stop_check=True):
    if not hasattr(legacy.DriveRun, "_plain_init"):
        legacy.DriveRun._plain_init = legacy.DriveRun.__init__

        def init(self, drive, models, settings, save_at=(), road_name=None):
            inner = getattr(models, "models", models)          # own-car learning wraps the models
            if hasattr(type(inner), "bind_drive"):
                inner.bind_drive(drive)
            legacy.DriveRun._plain_init(self, drive, models, settings, save_at, road_name)
        legacy.DriveRun.__init__ = init
    if compass:
        legacy.COMPASS_ROAD_TRUST_DEG = 20.0
        legacy.COMPASS_DOUBT_S = 5
        legacy.COMPASS_CLEAN_FIELD = 0.3
    if stop_check and not hasattr(legacy.DriveRun, "_v10_tunnel"):
        legacy.DriveRun._v10_tunnel = legacy.DriveRun.tunnel

        def tunnel(self, start, n_rows, settings=None):
            cfg = settings if settings is not None else self.cfg
            if cfg.use_stop_detector and not stop_detector_ok(self, self.outage_start(start), cfg.stop_probability):
                cfg = copy.copy(cfg)
                cfg.use_stop_detector = False
            return legacy.DriveRun._v10_tunnel(self, start, n_rows, cfg)
        legacy.DriveRun.tunnel = tunnel


def gravity_follows_gps(change, yaw):
    """True if the turn rate about gravity tracks the GPS heading changes, with about the right size."""
    if np.std(yaw) < 1e-6 or np.std(change) < 1e-6:
        return False
    centred = yaw - yaw.mean()                                 # a gyro bias shifts the mean, not the slope
    slope = float(centred @ (change - change.mean()) / max(centred @ centred, 1e-9))
    return float(np.corrcoef(yaw, change)[0, 1]) >= GPS_GATE_CORR and GPS_GATE_SLOPE[0] <= slope <= GPS_GATE_SLOPE[1]


def gyro_bias_from_gps(rate_gap):
    """Gyro bias in rad/s from the gap between GPS and gyro turn rates, or 0 if it is not clearly there."""
    if len(rate_gap) < GRAVITY_BIAS_PAIRS:
        return 0.0
    bias = float(np.median(rate_gap))
    spread = 1.4826 * np.median(np.abs(rate_gap - bias)) / np.sqrt(len(rate_gap))
    return bias if abs(bias) >= GRAVITY_BIAS_SIGMAS * spread else 0.0


def install_gravity_yaw(use_gps_gate=True):
    """Before a phone's gyro is calibrated, turn with the axis gravity gives, if it fits better than the typical phone.

    The car turns about the vertical, and the accelerometer shows which way is up in the phone's own axes.
    Two tests can accept it: the gyro's main axis lines up with gravity, or the turn rate about gravity follows GPS turns.
    The second matters on a straight motorway, where the gyro's main axis is the car pitching over bumps, not turning.
    The gyro's bias comes from the gap between GPS turns and gyro turns. Real ones seen: 2 deg/s on a comma phone, 12 deg/s on a Galaxy S10.
    If recent GPS turns exist, the candidate that explains them better is used. Some recordings store gyro and
    accelerometer in different axes, and the check against GPS catches that. Without turns, gravity is preferred
    only if the accelerometer shows a steady vertical.
    """
    if hasattr(legacy, "_v10_calibrate"):
        return
    legacy._v10_calibrate = legacy.calibrate

    def calibrate(drive, fixes, gyro_cum, mag_smooth, upto_row, gyro_history_s=600, compass_history_s=1200, gyro_prior=None):
        gyro, compass = legacy._v10_calibrate(drive, fixes, gyro_cum, mag_smooth, upto_row, gyro_history_s, compass_history_s, gyro_prior)
        if gyro.ok or gyro_prior is None or upto_row < 100:
            return gyro, compass
        acc = drive[["ax", "ay", "az"]].values[max(upto_row - 300, 0):upto_row]
        up = np.nanmean(acc, axis=0)
        size = np.linalg.norm(up)
        if not np.isfinite(size) or abs(size - 9.8) > 1.5:
            return gyro, compass
        candidate = -up / size
        # a car turns about the vertical, so the gyro's main axis must line up with gravity. If not, these two sensors
        # do not share axes in this recording, and gravity says nothing about the gyro.
        rows = np.arange(max(upto_row - gyro_history_s * legacy.HZ, 0), upto_row)
        rows = rows[drive["gps_speed"].values[rows] > 2]
        if len(rows) < 200:
            return gyro, compass
        rates = drive[["gx", "gy", "gz"]].values[rows]
        values, vectors = np.linalg.eigh(np.cov((rates - rates.mean(0)).T))
        axis_ok = values[-1] >= 0.5 * values.sum() and abs(vectors[:, -1] @ candidate) >= AXIS_AGREEMENT
        speed, course = drive["gps_speed"].values, np.radians(drive["gps_course"].values)
        recent = fixes[(fixes < upto_row) & (fixes >= upto_row - gyro_history_s * legacy.HZ)]
        recent = recent[np.r_[True, np.diff(recent // (3 * legacy.HZ)) > 0]] if len(recent) else recent
        a, b = (recent[:-1], recent[1:]) if len(recent) > 1 else (np.array([], int), np.array([], int))
        moving = (speed[a] > 4) & (speed[b] > 4) & ((b - a) <= 15 * legacy.HZ) if len(a) else np.array([], bool)
        a, b = a[moving], b[moving]
        turns_ok, bias = False, 0.0
        if len(a) >= 5:
            change = np.array([legacy.wrap(course[j] - course[i]) for i, j in zip(a, b)])
            turned = (gyro_cum[b] - gyro_cum[a]) / legacy.HZ
            seconds = (b - a) / legacy.HZ
            yaw = turned @ candidate
            if use_gps_gate:                                   # gravity gives the axis, GPS turns give the bias
                bias = gyro_bias_from_gps((change - yaw) / seconds)
                if len(a) >= GPS_GATE_PAIRS and np.abs(change).sum() >= GPS_GATE_TURN_RAD:
                    turns_ok = gravity_follows_gps(change, yaw)
            if np.abs(change).sum() > 0.3:
                if np.abs(change - yaw - bias * seconds).sum() >= np.abs(change - turned @ gyro.k).sum():
                    return gyro, compass
        if not (axis_ok or turns_ok):
            return gyro, compass
        gyro.k, gyro.bias, gyro.ok = candidate, bias, True      # the engine only uses a calibration marked as usable
        return gyro, compass

    legacy.calibrate = calibrate


OWN_STOP_MIN_STOPPED_S = 20                # learn only from at least this many seconds of GPS-confirmed stops
OWN_STOP_MIN_MOVING_S = 60                 # and this many moving seconds
OWN_STOP_STILL = 0.5                       # m/s: GPS says stopped
OWN_STOP_MOVING = 3.0                      # m/s: GPS says moving


def own_stop_probability(run, row):
    """Stop probability for every second, learned only from GPS before `row`. None if it saw too few stops."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    fixes = run.fixes[(run.fixes < row) & (run.fixes >= row - STOP_CHECK_HISTORY_S * legacy.HZ)]
    seconds = np.unique(fixes // legacy.HZ)
    F = run.ai["F"]
    seconds = seconds[seconds < len(F)]
    speed = run.d["gps_speed"].values[seconds * legacy.HZ]
    stopped, moving = seconds[speed < OWN_STOP_STILL], seconds[speed > OWN_STOP_MOVING]
    if len(stopped) < OWN_STOP_MIN_STOPPED_S or len(moving) < OWN_STOP_MIN_MOVING_S:
        return None
    X = np.vstack([F[stopped], F[moving]])
    y = np.r_[np.ones(len(stopped)), np.zeros(len(moving))]
    model = HistGradientBoostingClassifier(max_iter=40, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=5, l2_regularization=1.0, class_weight="balanced", random_state=0).fit(X, y)
    return model.predict_proba(F)[:, 1].astype(np.float32)


def install_own_stop():
    """Replaces the plain switch-off in install() with an own-car detector when there are stops to learn from."""
    if hasattr(legacy.DriveRun, "_v11_tunnel"):
        return
    legacy.DriveRun._v11_tunnel = legacy.DriveRun._v10_tunnel

    def tunnel(self, start, n_rows, settings=None):
        cfg = settings if settings is not None else self.cfg
        row = self.outage_start(start)
        if not cfg.use_stop_detector or stop_detector_ok(self, row, cfg.stop_probability):
            return legacy.DriveRun._v11_tunnel(self, start, n_rows, cfg)
        if not hasattr(self, "own_stop_cache"):
            self.own_stop_cache = {}
        if row not in self.own_stop_cache:
            self.own_stop_cache[row] = own_stop_probability(self, row)
        learned = self.own_stop_cache[row]
        if learned is None:
            cfg = copy.copy(cfg)
            cfg.use_stop_detector = False
            return legacy.DriveRun._v11_tunnel(self, start, n_rows, cfg)
        before = self.ai["p_stop"]
        self.ai = {**self.ai, "p_stop": learned}
        try:
            return legacy.DriveRun._v11_tunnel(self, start, n_rows, cfg)
        finally:
            self.ai = {**self.ai, "p_stop": before}

    legacy.DriveRun.tunnel = tunnel


ANCHOR_GOOD_ACCURACY_M = 30.0              # a fix this accurate can start dead reckoning
ANCHOR_BAD_ACCURACY_M = 50.0               # a fix worse than this is not trusted: the phone may be guessing
ANCHOR_LOOK_BACK_S = 120                   # how far back to look for a good fix


def good_anchor(fixes, accuracy, row):
    """The fix to start from for an outage at `row`. It is the latest fix, unless that one looks unreliable."""
    before = fixes[fixes <= row]
    if not len(before):
        return row
    latest = int(before[-1])
    if accuracy[latest] <= ANCHOR_BAD_ACCURACY_M:
        return latest
    good = before[(before >= row - ANCHOR_LOOK_BACK_S * legacy.HZ) & (accuracy[before] <= ANCHOR_GOOD_ACCURACY_M)]
    return int(good[-1]) if len(good) else latest


def install_good_anchor():
    if hasattr(legacy.DriveRun, "_v10_outage_start"):
        return
    legacy.DriveRun._v10_outage_start = legacy.DriveRun.outage_start
    legacy.DriveRun._v10_gps_on_pass = legacy.DriveRun._gps_on_pass

    def gps_on_pass(self, save_at):                        # the filter state must also be remembered at those fixes
        accuracy = self.d["gps_accuracy"].values
        return legacy.DriveRun._v10_gps_on_pass(self, set(save_at) | {good_anchor(self.fixes, accuracy, int(r)) for r in save_at})

    def outage_start(self, start):
        anchor = good_anchor(self.fixes, self.d["gps_accuracy"].values, start)
        return anchor if anchor in self.saved else legacy.DriveRun._v10_outage_start(self, start)

    legacy.DriveRun._gps_on_pass = gps_on_pass
    legacy.DriveRun.outage_start = outage_start
