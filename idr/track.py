"""Everything measured so far on a drive, by row. Batch fills it at once; live appends one row at a time. The engine reads it only by row number, so it cannot look ahead."""
import numpy as np
import pandas as pd

from .roads import LocalFrame
from .settings import HZ


def gps_fix_rows(lat, lon, speed, course):
    """Row numbers where the phone delivers a new GPS fix."""
    cols = pd.DataFrame(dict(a=lat, b=lon, c=speed, d=course))
    new = (cols.diff().abs().sum(axis=1) > 0).to_numpy().copy()
    new[0] = True
    ok = (lat != 0) & np.isfinite(lat)
    return np.where(new & ok)[0]


class Track:
    @classmethod
    def from_frame(cls, d):
        t = cls.__new__(cls)
        t.n = len(d)
        t.acc = d[["ax", "ay", "az"]].values
        t.gyro_raw = d[["gx", "gy", "gz"]].values
        t.gyro = t.gyro_raw.astype(float)
        t.gyro_cum = np.vstack([np.zeros(3), np.cumsum(t.gyro, axis=0)])[:-1]
        t.mag = d[["mx", "my", "mz"]].rolling(HZ, min_periods=1).mean().values
        t.gps_lat, t.gps_lon = d["gps_lat"].values, d["gps_lon"].values
        t.gps_speed, t.gps_course, t.gps_accuracy = d["gps_speed"].values, d["gps_course"].values, d["gps_accuracy"].values
        t.fixes = gps_fix_rows(t.gps_lat, t.gps_lon, t.gps_speed, t.gps_course)
        t.frame = LocalFrame(t.gps_lat[t.fixes[0]], t.gps_lon[t.fixes[0]])
        t.gps_x, t.gps_y = t.frame.to_xy(t.gps_lat, t.gps_lon)
        t.is_fix = np.zeros(t.n, bool)
        t.is_fix[t.fixes] = True
        same = (d[["ax", "ay", "az"]].diff().abs().sum(axis=1) == 0).values
        t.same_cum = np.r_[0, np.cumsum(same)]
        return t

    def __init__(self, capacity=36000, dtype=np.float32):
        """Empty, for live use. Sensor columns keep the phone's own number format."""
        self.n, self.cap = 0, capacity
        self.acc = np.full((capacity, 3), np.nan, dtype)
        self.gyro_raw = np.full((capacity, 3), np.nan, dtype)
        self.gyro = np.zeros((capacity, 3))
        self.gyro_cum = np.zeros((capacity, 3))
        self.mag_raw = np.full((capacity, 3), np.nan)
        self.mag = np.full((capacity, 3), np.nan)
        self.gps_lat, self.gps_lon = np.zeros(capacity), np.zeros(capacity)
        self.gps_speed, self.gps_course, self.gps_accuracy = np.zeros(capacity, dtype), np.zeros(capacity, dtype), np.full(capacity, 999.0, dtype)
        self.gps_x, self.gps_y = np.full(capacity, np.nan), np.full(capacity, np.nan)
        self.is_fix = np.zeros(capacity, bool)
        self.same_cum = np.zeros(capacity + 1)
        self._fixes = np.zeros(capacity // 4, int)
        self.fixes = self._fixes[:0]
        self.frame = None

    def _grow(self):
        for name in ("acc", "gyro_raw", "gyro", "gyro_cum", "mag_raw", "mag", "gps_lat", "gps_lon", "gps_speed", "gps_course", "gps_accuracy", "gps_x", "gps_y", "is_fix", "same_cum"):
            a = getattr(self, name)
            setattr(self, name, np.concatenate([a, np.zeros_like(a)]))
        self.cap *= 2

    def append(self, acc, gyro, mag, fix=None):
        """One row. `fix` is (lat, lon, speed, course, accuracy) when a new GPS fix arrived with this row. Returns the row number."""
        if self.n >= self.cap:
            self._grow()
        i = self.n
        self.acc[i], self.gyro_raw[i] = acc, gyro
        self.gyro[i] = self.gyro_raw[i].astype(float)
        if i:
            self.gyro_cum[i] = self.gyro_cum[i - 1] + self.gyro[i - 1]
        self.mag_raw[i] = mag
        part = self.mag_raw[max(i - HZ + 1, 0):i + 1]
        self.mag[i] = part.mean(axis=0) if np.isfinite(part).all() else np.array([np.nanmean(c) if np.isfinite(c).any() else np.nan for c in part.T])
        same = i == 0 or float(np.nansum(np.abs(self.acc[i].astype(float) - self.acc[i - 1].astype(float)))) == 0
        self.same_cum[i + 1] = self.same_cum[i] + same
        if i:
            for a in (self.gps_lat, self.gps_lon, self.gps_speed, self.gps_course, self.gps_accuracy, self.gps_x, self.gps_y):
                a[i] = a[i - 1]
        if fix is not None and fix[0] != 0 and np.isfinite(fix[0]):
            self.gps_lat[i], self.gps_lon[i], self.gps_speed[i], self.gps_course[i], self.gps_accuracy[i] = fix
            if self.frame is None:
                self.frame = LocalFrame(fix[0], fix[1])
            self.gps_x[i], self.gps_y[i] = self.frame.to_xy(fix[0], fix[1])
            self.is_fix[i] = True
            k = len(self.fixes)
            if k >= len(self._fixes):
                self._fixes = np.concatenate([self._fixes, np.zeros_like(self._fixes)])
            self._fixes[k] = i
            self.fixes = self._fixes[:k + 1]
        self.n = i + 1
        return i
