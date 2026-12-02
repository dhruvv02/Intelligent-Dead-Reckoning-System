"""Gyro and compass calibration from GPS fixes before a given row. Nothing from the future."""
import math

import numpy as np

from .kalman import wrap
from .settings import (AXIS_AGREEMENT, GPS_GATE_CORR, GPS_GATE_PAIRS, GPS_GATE_SLOPE, GPS_GATE_TURN_RAD, GRAVITY_BIAS_PAIRS, GRAVITY_BIAS_SIGMAS, GYRO_LEARN_PAIRS, GYRO_LEARN_R2, GYRO_MIN_R2, GYRO_PRIOR_WEIGHT,
                       GYRO_USELESS_R2, GYRO_USELESS_TURNS, HZ)


class GyroCalibration:
    """turn_rate = k . gyro + bias. Finds the turning axis, sign, scale and bias."""

    def __init__(self, prior=None):
        self.k, self.bias, self.ok = (np.zeros(3) if prior is None else np.array(prior, float)), 0.0, False
        self.prior = self.k.copy()
        self.own = None                                    # this phone's own calibration, once known
        self.useless = False                               # enough GPS pairs, yet the gyro explains no turning

    def fit(self, gyro_sum, heading_change, dt):
        if len(heading_change) < 12 or np.abs(heading_change).sum() < 1.5:
            return self
        if len(heading_change) >= GYRO_LEARN_PAIRS:
            P = np.c_[gyro_sum, dt]
            plain = np.linalg.lstsq(P, heading_change, rcond=None)[0]
            res = heading_change - P @ plain
            keep = np.abs(res) < 3 * np.median(np.abs(res)) + 0.02
            plain = np.linalg.lstsq(P[keep], heading_change[keep], rcond=None)[0]
            r2_plain = 1 - np.var(heading_change[keep] - P[keep] @ plain) / max(np.var(heading_change[keep]), 1e-9)
            if r2_plain > GYRO_LEARN_R2:
                self.own = self.prior = plain[:3].copy()
            self.useless = r2_plain < GYRO_USELESS_R2 and np.abs(heading_change).sum() > GYRO_USELESS_TURNS      # a straight motorway says nothing about the gyro
        A, y = np.c_[gyro_sum, dt], heading_change - gyro_sum @ self.prior
        pull = np.diag([GYRO_PRIOR_WEIGHT] * 3 + [0.0])
        for _ in range(2):                                 # fit, drop outliers, fit again
            coef = np.linalg.solve(A.T @ A + pull + 1e-9 * np.eye(4), A.T @ y)
            res = y - A @ coef
            keep = np.abs(res) < 3 * np.median(np.abs(res)) + 0.02
            A, y = A[keep], y[keep]
        total = y + A[:, :3] @ self.prior
        r2 = 1 - np.var(y - A @ coef) / max(np.var(total), 1e-9)
        if r2 > GYRO_MIN_R2:
            self.k, self.bias, self.ok = self.prior + coef[:3], float(coef[3]), True
        return self

    def turn_rate(self, gyro):
        return float(self.k @ gyro + self.bias)


class CompassCalibration:
    """[cos h, sin h] = W . [mx, my, mz, 1]: learns the car's magnetic distortion and gives a heading that does not drift."""

    def __init__(self):
        self.W, self.ok, self.sigma, self.field = None, False, math.pi, 0.0

    def fit(self, mag, course, min_fixes=20, max_error_deg=15.0):
        if len(course) < min_fixes:
            return self
        A = np.c_[mag, np.ones(len(mag))]
        W, *_ = np.linalg.lstsq(A, np.c_[np.cos(course), np.sin(course)], rcond=None)
        pred = A @ W
        err = np.abs([wrap(a) for a in np.arctan2(pred[:, 1], pred[:, 0]) - course])
        median_err = float(np.median(err))
        if math.degrees(median_err) < max_error_deg:
            self.W, self.ok = W, True
            self.sigma = 1.5 * median_err
            self.field = float(np.median(np.linalg.norm(mag, axis=1)))
        return self

    def heading(self, mag_row):
        c, s = np.r_[mag_row, 1.0] @ self.W
        return math.atan2(s, c)

    def is_disturbed(self, mag_row, tolerance):
        return abs(np.linalg.norm(mag_row) - self.field) > tolerance * self.field


def gravity_follows_gps(change, yaw):
    """True if the turn rate about gravity tracks the GPS heading changes, with about the right size."""
    if np.std(yaw) < 1e-6 or np.std(change) < 1e-6:
        return False
    centred = yaw - yaw.mean()                             # a gyro bias shifts the mean, not the slope
    slope = float(centred @ (change - change.mean()) / max(centred @ centred, 1e-9))
    return float(np.corrcoef(yaw, change)[0, 1]) >= GPS_GATE_CORR and GPS_GATE_SLOPE[0] <= slope <= GPS_GATE_SLOPE[1]


def gyro_bias_from_gps(rate_gap):
    """Gyro bias in rad/s from the gap between GPS and gyro turn rates, or 0 if it is not clearly there."""
    if len(rate_gap) < GRAVITY_BIAS_PAIRS:
        return 0.0
    bias = float(np.median(rate_gap))
    spread = 1.4826 * np.median(np.abs(rate_gap - bias)) / np.sqrt(len(rate_gap))
    return bias if abs(bias) >= GRAVITY_BIAS_SIGMAS * spread else 0.0


def _gps_fit(t, upto_row, gyro_history_s, compass_history_s, gyro_prior):
    speed, course = t.gps_speed, np.radians(t.gps_course)
    fixes = t.fixes
    gyro = GyroCalibration(gyro_prior)
    f = fixes[(fixes < upto_row) & (fixes >= upto_row - gyro_history_s * HZ)]
    f = f[np.r_[True, np.diff(f // (5 * HZ)) > 0]] if len(f) else f      # at least about 5 s apart: enough turning per pair
    if len(f) >= 3:
        a, b = f[:-1], f[1:]
        good = (speed[a] > 4) & (speed[b] > 4) & ((b - a) <= 15 * HZ)
        a, b = a[good], b[good]
        change = np.array([wrap(course[j] - course[i]) for i, j in zip(a, b)])
        gyro.fit((t.gyro_cum[b] - t.gyro_cum[a]) / HZ, change, (b - a) / HZ)
    compass = CompassCalibration()
    f = fixes[(fixes < upto_row) & (fixes >= upto_row - compass_history_s * HZ)]
    f = f[speed[f] > 5]                                    # GPS heading is reliable when moving
    f = f[np.isfinite(t.mag[f]).all(axis=1)]
    compass.fit(t.mag[f], course[f])
    return gyro, compass


def calibrate(t, upto_row, gyro_history_s=600, compass_history_s=1200, gyro_prior=None):
    """Both calibrations. Before a phone's gyro is fitted, turns with the axis gravity gives, if it fits better than the typical phone.

    The car turns about the vertical, and the accelerometer shows which way is up in the phone's axes. Two tests can accept it: the gyro's main axis lines up with gravity,
    or the turn rate about gravity follows GPS turns, which matters on a straight motorway where the main axis is the car pitching. The bias comes from the gap between GPS and gyro turns.
    """
    gyro, compass = _gps_fit(t, upto_row, gyro_history_s, compass_history_s, gyro_prior)
    if gyro.ok or gyro_prior is None or upto_row < 100:
        return gyro, compass
    up = np.nanmean(t.acc[max(upto_row - 300, 0):upto_row], axis=0)
    size = np.linalg.norm(up)
    if not np.isfinite(size) or abs(size - 9.8) > 1.5:
        return gyro, compass
    candidate = -up / size
    rows = np.arange(max(upto_row - gyro_history_s * HZ, 0), upto_row)
    rows = rows[t.gps_speed[rows] > 2]
    if len(rows) < 200:
        return gyro, compass
    rates = t.gyro[rows]
    values, vectors = np.linalg.eigh(np.cov((rates - rates.mean(0)).T))
    axis_ok = values[-1] >= 0.5 * values.sum() and abs(vectors[:, -1] @ candidate) >= AXIS_AGREEMENT
    speed, course = t.gps_speed, np.radians(t.gps_course)
    fixes = t.fixes
    recent = fixes[(fixes < upto_row) & (fixes >= upto_row - gyro_history_s * HZ)]
    recent = recent[np.r_[True, np.diff(recent // (3 * HZ)) > 0]] if len(recent) else recent
    a, b = (recent[:-1], recent[1:]) if len(recent) > 1 else (np.array([], int), np.array([], int))
    moving = (speed[a] > 4) & (speed[b] > 4) & ((b - a) <= 15 * HZ) if len(a) else np.array([], bool)
    a, b = a[moving], b[moving]
    turns_ok, bias = False, 0.0
    if len(a) >= 5:
        change = np.array([wrap(course[j] - course[i]) for i, j in zip(a, b)])
        turned = (t.gyro_cum[b] - t.gyro_cum[a]) / HZ
        seconds = (b - a) / HZ
        yaw = turned @ candidate
        bias = gyro_bias_from_gps((change - yaw) / seconds)
        if len(a) >= GPS_GATE_PAIRS and np.abs(change).sum() >= GPS_GATE_TURN_RAD:
            turns_ok = gravity_follows_gps(change, yaw)
        if np.abs(change).sum() > 0.3 and np.abs(change - yaw - bias * seconds).sum() >= np.abs(change - turned @ gyro.k).sum():
            return gyro, compass
    if not (axis_ok or turns_ok):
        return gyro, compass
    gyro.k, gyro.bias, gyro.ok = candidate, bias, True
    return gyro, compass
