"""The engine: a filter that runs along the drive while GPS is on, and an Outage that continues from a remembered moment with GPS off, one row at a time."""
import copy
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .calibration import CompassCalibration, GyroCalibration, calibrate
from .features import ai_features, bumps_per_second, detect_bumps
from .kalman import VehicleFilter, wrap
from .models import anchored_rows
from .roads import MapParticleFilter, RoadGraph
from .settings import (AI_CHECK_HISTORY_S, AI_CHECK_MARGIN, AI_CHECK_MIN_PAIRS, AI_CHECK_PRIOR, ANCHOR_BAD_ACCURACY_M, ANCHOR_GOOD_ACCURACY_M, ANCHOR_LOOK_BACK_S, ANCHOR_MAX_S, COMPASS_CLEAN_FIELD, COMPASS_DOUBT_S, COMPASS_ROAD_MASS,
                       COMPASS_ROAD_TRUST_DEG, COMPASS_ROAD_VOTE_DEG, FIX_CHECK_FIXES, FIX_CHECK_M, FIX_CHECK_SHARE, FIX_CHECK_WINDOW_S, FilterSettings, GPS_RETURN_DRIFT, HEALTH_FROZEN_LIMIT, HEALTH_WINDOW_S, HZ, MAP_FALLBACK_FIT, MAP_RESTART_SD,
                       MAP_RETRY_S, MAP_SPEED_SCALE_SD, OBD_MAP_SPEED_SCALE_SD, OBD_SIGMA, OWN_STOP_MIN_MOVING_S, OWN_STOP_MIN_STOPPED_S, OWN_STOP_MOVING, OWN_STOP_STILL, RECALIBRATE_EVERY_S, START_COURSE_DIFF_DEG, START_FIX_MAX_ACCURACY_M,
                       STOP_CHECK_FALSE_LIMIT, STOP_CHECK_HISTORY_S, STOP_CHECK_MIN_SECONDS, STOP_CHECK_MOVING)


def good_anchor(fixes, accuracy, row):
    """The fix to start from for an outage at `row`. It is the latest fix, unless that one looks unreliable."""
    before = fixes[fixes <= row]
    if not len(before):
        return row
    latest = int(before[-1])
    if accuracy[latest] <= ANCHOR_BAD_ACCURACY_M:
        return latest
    good = before[(before >= row - ANCHOR_LOOK_BACK_S * HZ) & (accuracy[before] <= ANCHOR_GOOD_ACCURACY_M)]
    return int(good[-1]) if len(good) else latest


class DriveRun:
    """Batch: pass save_at and all data is processed at once. Live: construct with live=True and call add_second() and gps_on_step() row by row, as idr/live.py does."""

    def __init__(self, track, stack, settings=None, save_at=(), road_path=None, obd=None, high=None, road_series=None, live=False):
        self.t, self.stack, self.cfg = track, stack, settings or FilterSettings()
        self.road_path, self.obd, self._high, self._road_series = road_path, obd, high, road_series
        self.saved, self.healthy, self.own_stop_cache = {}, {}, {}
        self.save_at = set()
        self.base = stack.base
        self.prior = getattr(self.base, "gyro_prior", None)
        self.f, self.gyro_cal, self.compass_cal = VehicleFilter(self.cfg), GyroCalibration(self.prior), CompassCalibration()
        self.started, self.g_useless = False, False
        self.road = None
        stack.bind(self)
        if live:
            self.n_sec = 0
            n = 7200
            self.ai_speed, self.ai_sigma, self.ai_stop = np.zeros(n), np.zeros(n), np.zeros(n)
            self.ai_bump = np.zeros(n, bool)
            self.ai_F = np.zeros((n, len(self.base.columns)), np.float32)
            self._gps_sec = np.zeros(n)
            return
        F = ai_features(track.acc, track.gyro)
        self.ai_speed, self.ai_sigma, self.ai_stop = self.base.predict(F)
        self.ai_bump = bumps_per_second(detect_bumps(track.acc, track.gyro))
        self.ai_F = F[self.base.columns].values.astype(np.float32)
        self.n_sec = len(self.ai_speed)
        self._gps_sec = np.asarray(track.gps_speed[::HZ]).astype(float)
        self.road = RoadGraph.load(road_path, track.frame)
        self.save_at = {int(r) for r in save_at} | {good_anchor(track.fixes, track.gps_accuracy, int(r)) for r in save_at}
        for i in range(track.n):
            self.gps_on_step(i)

    # what the speed stack may read
    def F(self):
        return self.ai_F[:self.n_sec]

    def gps(self):
        return self._gps_sec[:self.n_sec]

    def road_series(self):
        return self._road_series

    def high(self):
        return self._high

    def gps_update(self, f, i):
        t = self.t
        f.update_gps(t.gps_x[i], t.gps_y[i], t.gps_accuracy[i], t.gps_speed[i], math.radians(t.gps_course[i]))

    def recalibrate_if_due(self, i):
        if i > 0 and i % (RECALIBRATE_EVERY_S * HZ) == 0:
            g, c = calibrate(self.t, i, gyro_prior=self.prior)
            self.g_useless = g.useless
            self.prior = g.own if g.own is not None else self.prior
            self.gyro_cal = g if g.ok else self.gyro_cal
            self.compass_cal = c if c.ok else self.compass_cal

    def add_second(self, row, bump, gps_speed, high=None):
        """Live: the features of a new second, as a dict."""
        j = self.n_sec
        if j >= len(self.ai_speed):
            for name in ("ai_speed", "ai_sigma", "ai_stop", "ai_bump", "ai_F", "_gps_sec"):
                a = getattr(self, name)
                setattr(self, name, np.concatenate([a, np.zeros_like(a)]))
        X = pd.DataFrame([row], columns=self.base.columns)
        speed, sigma, stop = self.base.predict(X)
        self.ai_speed[j], self.ai_sigma[j], self.ai_stop[j] = speed[0], sigma[0], stop[0]
        self.ai_bump[j] = bump
        self.ai_F[j] = X.values[0].astype(np.float32)
        self._gps_sec[j] = float(gps_speed)
        self.n_sec = j + 1

    def gps_on_step(self, i, save=None):
        """One row with GPS available. Recalibrates once a minute and remembers the filter at chosen rows."""
        t = self.t
        self.recalibrate_if_due(i)
        if (i in self.save_at) if save is None else save:
            self.saved[i] = (self.f.copy(), self.gyro_cal, self.compass_cal)
            self.healthy[i] = self.sensors_ok(i) and not self.g_useless
        if not self.started:
            if t.is_fix[i]:
                self.gps_update(self.f, i)
                self.started = True
            return
        self.step(self.f, self.gyro_cal, self.compass_cal, i)
        if t.is_fix[i]:
            self.gps_update(self.f, i)

    def step(self, f, gyro_cal, compass_cal, i, plan_speed=None, in_outage=False, road_bearing=None, p_stop=None):
        """One 0.1 s step without GPS: gyro predict; once a second compass and speed. plan_speed(j) gives an outage's own speed and sigma for second j, or None."""
        t = self.t
        f.predict(gyro_cal.turn_rate(t.gyro[i]), 1.0 / HZ)
        if i % HZ:
            return
        cfg = f.cfg
        if cfg.use_compass and compass_cal.ok and np.isfinite(t.mag[i]).all() and not compass_cal.is_disturbed(t.mag[i], cfg.compass_field_tolerance):
            heading = compass_cal.heading(t.mag[i])
            if road_bearing is not None:                   # steel disturbs a compass, a road cannot be disturbed
                use = abs(wrap(heading - road_bearing)) < math.radians(COMPASS_ROAD_VOTE_DEG)
                doubt = COMPASS_ROAD_TRUST_DEG and abs(wrap(road_bearing - f.s[2])) > math.radians(COMPASS_ROAD_TRUST_DEG)     # the road is a fair judge only if the gyro agrees with it
                f.road_doubt = f.road_doubt + 1 if doubt else 0
                if doubt and f.road_doubt >= COMPASS_DOUBT_S and not compass_cal.is_disturbed(t.mag[i], COMPASS_CLEAN_FIELD):
                    use = True
            else:
                use = cfg.compass_in_outage or not in_outage or not gyro_cal.ok
            if use:
                f.update_compass(heading, compass_cal.sigma)
        j = i // HZ
        if j >= self.n_sec:
            return
        speed, sigma = self.ai_speed[j], self.ai_sigma[j]
        if plan_speed is not None:
            got = plan_speed(j)
            if got is not None:
                speed, sigma = got
        stop = self.ai_stop[j] if p_stop is None else p_stop(j)
        f.update_ai(max(speed, 0.0), sigma, stop, bool(self.ai_bump[j]))

    def sensors_ok(self, row):
        """False if most recent motion-sensor rows are copies of the row before (a frozen sensor)."""
        start = max(row - HEALTH_WINDOW_S * HZ, 0)
        return (self.t.same_cum[row] - self.t.same_cum[start]) <= HEALTH_FROZEN_LIMIT * max(row - start, 1)

    def predict_fix(self, g, f):
        """Where fix row f should be according to fix row g, and how far off it may be."""
        t = self.t
        speed, course = t.gps_speed, t.gps_course
        dt, v = (f - g) / HZ, (speed[g] + speed[f]) / 2
        mid = np.angle(np.exp(1j * np.radians(course[g])) + np.exp(1j * np.radians(course[f])))     # the chord of a bend
        return (t.gps_x[g] + v * dt * math.sin(mid), t.gps_y[g] + v * dt * math.cos(mid), FIX_CHECK_M + FIX_CHECK_SHARE * v * dt)

    def fix_agrees(self, g, f):
        px, py, allowed = self.predict_fix(g, f)
        return math.hypot(self.t.gps_x[f] - px, self.t.gps_y[f] - py) <= allowed

    def trusted_fix(self, f):
        """The position of fix row f, checked against recent fixes. A fix that agrees with none is a bounced signal, common at a tunnel entrance: use the prediction from the newest consistent fix."""
        t = self.t
        x, y = t.gps_x[f], t.gps_y[f]
        k = int(np.searchsorted(t.fixes, f))
        recent = [int(g) for g in t.fixes[max(k - FIX_CHECK_FIXES, 0):k] if (f - g) / HZ <= FIX_CHECK_WINDOW_S][::-1]
        if len(recent) < 2:
            return x, y
        if any(self.fix_agrees(g, f) for g in recent):
            return x, y
        good = [g for g, older in zip(recent, recent[1:]) if self.fix_agrees(older, g)]
        px, py, _ = self.predict_fix(good[0] if good else recent[-1], f)
        return px, py

    def speed_choice(self, row, seed=0, n_pairs=300):
        """Practice on the GPS just before the outage: the speed source with the smallest error on this phone ("normal", "relative" or "hold" the last GPS speed), and how far to trust its changes."""
        tracker, t = self.stack.tracker, self.t
        if tracker is not None and tracker.ratio(row // HZ) is not None and t.gps_speed[row] >= tracker.GATE:
            return "normal", 1.0                           # the wheel tracker needs the trees' full values
        if getattr(self.base, "relative", None) is None:
            return "normal", 1.0
        F, gps = self.F(), t.gps_speed[:t.n:HZ]
        f = t.fixes[(t.fixes < row) & (t.fixes >= row - AI_CHECK_HISTORY_S * HZ)]
        sec = np.unique(f // HZ)
        sec = sec[sec < len(F)]
        if len(sec) < 2:
            return "normal", 1.0
        rng = np.random.default_rng(seed)
        b, a = rng.choice(sec, n_pairs), rng.choice(sec, n_pairs)
        ok = (a < b) & (b - a <= ANCHOR_MAX_S)
        if ok.sum() < AI_CHECK_MIN_PAIRS:
            return "normal", 1.0
        b, a = b[ok], a[ok]
        real = gps[b] - gps[a]
        said = self.base.anchored.predict(anchored_rows(F, gps, b, a))
        gain = float(np.clip((said @ real + AI_CHECK_PRIOR) / max(said @ said + AI_CHECK_PRIOR, 1e-6), 0.0, 1.0))
        best, trust, least = "normal", gain, np.abs(real - gain * said).mean() * AI_CHECK_MARGIN
        error_hold = np.abs(real).mean()
        if error_hold < least:
            best, trust, least = "hold", 0.0, error_hold
        said = self.base.relative.predict(anchored_rows(F, gps, b, a, relative=True))
        gain = float(np.clip((said @ real + AI_CHECK_PRIOR) / max(said @ said + AI_CHECK_PRIOR, 1e-6), 0.0, 1.0))
        error = np.abs(real - gain * said).mean()
        if error < least:
            best, trust, least = "relative", gain, error
        return best, trust

    def outage_start(self, start):
        anchor = good_anchor(self.t.fixes, self.t.gps_accuracy, start)
        if anchor in self.saved:
            return anchor
        last = self.t.fixes[self.t.fixes <= start]
        if len(last) and int(last[-1]) in self.saved:
            return int(last[-1])
        return start

    def stop_detector_ok(self, row, threshold):
        """False if the detector has been saying "stopped" while GPS shows the car moving."""
        t = self.t
        fixes = t.fixes[(t.fixes < row) & (t.fixes >= row - STOP_CHECK_HISTORY_S * HZ)]
        seconds = np.unique(fixes // HZ)
        seconds = seconds[seconds < self.n_sec]
        moving = seconds[t.gps_speed[seconds * HZ] > STOP_CHECK_MOVING]
        if len(moving) < STOP_CHECK_MIN_SECONDS:
            return True
        return float(np.mean(self.ai_stop[moving] > threshold)) <= STOP_CHECK_FALSE_LIMIT

    def own_stop(self, row):
        """A stop detector learned only from GPS before `row`, or None if it saw too few stops."""
        if row not in self.own_stop_cache:
            t, F = self.t, self.F()
            fixes = t.fixes[(t.fixes < row) & (t.fixes >= row - STOP_CHECK_HISTORY_S * HZ)]
            seconds = np.unique(fixes // HZ)
            seconds = seconds[seconds < len(F)]
            speed = t.gps_speed[seconds * HZ]
            stopped, moving = seconds[speed < OWN_STOP_STILL], seconds[speed > OWN_STOP_MOVING]
            model = None
            if len(stopped) >= OWN_STOP_MIN_STOPPED_S and len(moving) >= OWN_STOP_MIN_MOVING_S:
                X = np.vstack([F[stopped], F[moving]])
                y = np.r_[np.ones(len(stopped)), np.zeros(len(moving))]
                model = HistGradientBoostingClassifier(max_iter=40, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=5, l2_regularization=1.0, class_weight="balanced", random_state=0)
                model.fit(X, y)
            self.own_stop_cache[row] = model
        return self.own_stop_cache[row]

    def tunnel(self, start, n_rows, settings=None, seed=None):
        """GPS off from `start` for n_rows samples, on a stored drive. Returns x, y for those rows."""
        o = Outage(self, start, settings, seed)
        xs, ys = np.empty(n_rows), np.empty(n_rows)
        if o.first > start:
            xs[0], ys[0] = o.f.s[0], o.f.s[1]
        for i in range(o.first, start + n_rows):
            x, y = o.advance(i)
            if i >= start:
                xs[i - start], ys[i - start] = x, y
        self.last_outage = o
        return xs, ys

    def gps_returns(self, f, x, y, outage_s):
        """GPS is back. The filter is uncertain now, whatever it believes, so the first fix must not be rejected: start from the best estimate and widen the uncertainty."""
        f.s[0], f.s[1] = x, y
        wide = max(30.0, GPS_RETURN_DRIFT * outage_s * max(f.s[3], 5.0))
        f.P[0, 1] = f.P[1, 0] = 0.0
        f.P[0, 0], f.P[1, 1] = max(f.P[0, 0], wide ** 2), max(f.P[1, 1], wide ** 2)
        f.P[2, 2] = max(f.P[2, 2], math.radians(30.0) ** 2)
        return f

    def calibration_at(self, start):
        _, g, c = self.saved[start]
        return g.ok, c.ok


class Outage:
    """Dead reckoning from the remembered moment at the last good fix. Call advance(i) for consecutive rows from .first on. seed fixes the particle filter's random numbers, normally the start row."""

    def __init__(self, run, start, settings=None, seed=None):
        self.run, self.start, self.seed = run, start, start if seed is None else seed
        t = run.t
        cfg = settings if settings is not None else run.cfg
        f0 = run.outage_start(start)
        self.p_stop = None
        if cfg.use_stop_detector and not run.stop_detector_ok(f0, cfg.stop_probability):
            learned = run.own_stop(f0)
            if learned is None:
                cfg = copy.copy(cfg)
                cfg.use_stop_detector = False
            else:
                self.p_stop = _LazyStop(run, learned)
        f, gyro_cal, compass_cal = run.saved[f0]
        f = f.copy()
        f.cfg = cfg
        self.healthy = run.healthy.get(f0, True)
        if not self.healthy:                               # bad motion sensors: GPS course, held speed, map
            gyro_cal = GyroCalibration()
            f.cfg = copy.copy(f.cfg)
            f.cfg.use_stop_detector, f.cfg.use_anchored_ai, f.cfg.use_ai_speed = False, False, False
        self.f, self.gyro_cal, self.compass_cal, self.f0 = f, gyro_cal, compass_cal, f0
        if f0 < start or (f0 == start and t.is_fix[f0]):
            run.step(f, gyro_cal, compass_cal, f0, p_stop=self.p_stop)     # the state right after the last fix
            run.gps_update(f, f0)
            self.first = f0 + 1
            accuracy = t.gps_accuracy[f0]
            if accuracy <= START_FIX_MAX_ACCURACY_M:       # between sparse fixes a biased speed lets the filter fall behind, and then it rejects the correct fix
                f.s[0], f.s[1] = run.trusted_fix(f0)
                f.P[0, 1] = f.P[1, 0] = 0.0
                f.P[0, 0] = f.P[1, 1] = max(accuracy, 3.0) ** 2
            if f.cfg.speed_source != "vehicle":
                f.s[3], f.P[3, 3] = t.gps_speed[f0], f.cfg.gps_speed_sigma ** 2
            if t.gps_speed[f0] > 4:                        # bad fixes can bend the heading too
                course = math.radians(t.gps_course[f0])
                if abs(wrap(course - f.s[2])) > math.radians(START_COURSE_DIFF_DEG):
                    f.s[2], f.P[2, 2] = course, math.radians(f.cfg.gps_course_sigma_deg) ** 2
            if not self.healthy:                           # the bad sensors corrupted the filter: start from GPS alone
                f.s[:4] = [*run.trusted_fix(f0), math.radians(t.gps_course[f0]), t.gps_speed[f0]]
        else:
            self.first = start
        self.j0 = f0 // HZ
        self.plan, self.obd_scale, self.source = None, None, "normal"
        relative = False
        base = run.base
        if f.cfg.speed_source == "vehicle" and run.obd is not None:
            self.obd_scale = self._obd_scale(f0)
        elif f.cfg.use_anchored_ai and f.cfg.use_ai_speed and getattr(base, "anchored", None) is not None:
            self.v0 = float(t.gps_speed[f0]) if self.first > f0 else float(f.s[3])
            self.source, trust = run.speed_choice(f0, seed=f0)
            relative = self.source == "relative"
            self.plan = run.stack.plan(self.j0, self.v0, relative, trust)
        self.pf = None
        self.speed_sd = OBD_MAP_SPEED_SCALE_SD if f.cfg.speed_source == "vehicle" else MAP_SPEED_SCALE_SD
        if f.cfg.use_map and run.road is not None:
            pos_sd = math.sqrt((f.P[0, 0] + f.P[1, 1]) / 2)
            self.pf = MapParticleFilter(run.road, f.s[0], f.s[1], f.s[2], pos_sd, np.random.default_rng(self.seed), self.speed_sd, self.healthy)
        self.moved, self.fits, self.est, self.road0, self.road_bearing = 0.0, [], None, None, None
        self.pending_road = {}                             # second -> road features a second earlier
        self.use_road = (self.plan is not None and f.cfg.use_map and f.cfg.speed_source == "phone" and getattr(base, "anchored_road", None) is not None and self.source != "hold"
                         and (not relative or base.relative_road is not None))
        self.trail = []                                    # for the track smoother
        self.on_map = False

    def _obd_scale(self, row, history_s=600):
        run, t = self.run, self.run.t
        f = t.fixes[(t.fixes < row) & (t.fixes >= row - history_s * HZ)]
        gps_v, obd_v = t.gps_speed[f], run.obd[np.minimum(f // HZ, len(run.obd) - 1)]
        ok = (gps_v > 5) & (obd_v > 5)
        return float(np.clip(np.median(gps_v[ok] / obd_v[ok]), 0.9, 1.1)) if ok.sum() >= 5 else 1.0

    def _speed(self, j):
        """This outage's own speed and sigma for second j, or None to use the plain speed model."""
        if j - self.j0 < 1:
            return None
        if self.obd_scale is not None:
            return (self.run.obd[j] * self.obd_scale, OBD_SIGMA) if j < len(self.run.obd) else None
        if self.plan is None:
            return None
        if j in self.pending_road:
            road_now, road_start = self.pending_road.pop(j)
            return self.plan.road(j, road_now, road_start), self.plan.sigma(j)
        return self.plan.anchored(j), self.plan.sigma(j)

    def advance(self, i):
        """One row with GPS off. Returns the estimated x, y."""
        f, run = self.f, self.run
        run.step(f, self.gyro_cal, self.compass_cal, i, self._speed, in_outage=True, road_bearing=self.road_bearing, p_stop=self.p_stop)
        self.trail.append((i, *f.last_predict, f.s.copy(), f.P.copy()))
        x, y = f.s[0], f.s[1]
        pf = self.pf
        self.on_map = False
        if pf is not None and not pf.ok and MAP_RETRY_S and (i - self.first) % (MAP_RETRY_S * HZ) == 0:
            pos_sd = math.sqrt((f.P[0, 0] + f.P[1, 1]) / 2)   # no road at the start: look again
            pf = self.pf = MapParticleFilter(run.road, x, y, f.s[2], pos_sd, np.random.default_rng(self.seed + i), self.speed_sd, self.healthy)
        if pf is not None and pf.ok:
            self.moved += f.s[3] / HZ
            if i % HZ == 0:
                self.est = pf.step(self.moved, f.s[2])
                self.fits.append(pf.fit)
                self.moved = 0.0
                bearing, mass = pf.road_direction()
                self.road_bearing = bearing if mass > COMPASS_ROAD_MASS else None
                if self.use_road:                          # next second's speed, knowing the road
                    self.road0 = pf.road_here() if self.road0 is None else self.road0
                    j = i // HZ
                    if j >= self.j0:
                        self.pending_road[j + 1] = (pf.road_here(), self.road0)
            if self.est is not None and (not self.healthy or len(self.fits) < 5 or np.mean(self.fits[-10:]) > MAP_FALLBACK_FIT):
                x, y = self.est
                x, y = x + self.moved * math.sin(f.s[2]), y + self.moved * math.cos(f.s[2])     # the map answers once a second: move on from it in between
                self.on_map = True
            elif self.est is not None and MAP_RESTART_SD:  # lost the road: restart near the last place
                x, y = self.est
                fresh = MapParticleFilter(run.road, x, y, f.s[2], MAP_RESTART_SD, np.random.default_rng(self.seed + i), self.speed_sd, self.healthy)
                if fresh.ok:
                    self.pf, self.fits = fresh, []
        return x, y

    def rts_track(self, start, n_rows, end_fix):
        """GPS is back at row end_fix. Runs the Kalman filter backwards from that fix, so the end error is shared out along the path. Returns x, y for the outage rows."""
        t, trail = self.run.t, self.trail
        state, P = trail[-1][4], trail[-1][5]
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        S = H @ P @ H.T + np.eye(2) * max(t.gps_accuracy[end_fix], 3.0) ** 2
        K = P @ H.T @ np.linalg.inv(S)
        smooth = state + K @ (np.array([t.gps_x[end_fix], t.gps_y[end_fix]]) - H @ state)
        xs, ys = np.full(n_rows, np.nan), np.full(n_rows, np.nan)
        for k in range(len(trail) - 1, -1, -1):
            if k < len(trail) - 1:
                _, s_pred, P_pred, F, _, _ = trail[k + 1]
                gain = trail[k][5] @ F.T @ np.linalg.inv(P_pred + 1e-9 * np.eye(4))
                gap = smooth - s_pred
                gap[2] = wrap(gap[2])
                smooth = trail[k][4] + gain @ gap
            if trail[k][0] >= start:
                xs[trail[k][0] - start], ys[trail[k][0] - start] = smooth[0], smooth[1]
        return xs, ys

    def rebuild_track(self, xs, ys, start, end_fix):
        """The path through the outage for the trip record: the average of the road track and the smoothed Kalman track, which limits the bad cases."""
        rx, ry = self.rts_track(start, len(xs), end_fix)
        return np.where(np.isnan(rx), xs, (xs + rx) / 2), np.where(np.isnan(ry), ys, (ys + ry) / 2)


class _LazyStop:
    """The own-car stop detector's value for a second, once that second's features exist."""

    def __init__(self, run, model):
        self.run, self.model, self.values = run, model, {}

    def __call__(self, j):
        if j not in self.values:
            F = self.run.F()
            rows = np.arange(j, len(F))
            self.values.update(zip(rows.tolist(), self.model.predict_proba(F[rows])[:, 1].astype(np.float32).tolist()))
        return self.values[j]
