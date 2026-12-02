"""The 89 per-second features the speed models read, for a whole drive at once (batch) and one sample at a time (live). Past data only."""
import numpy as np
import pandas as pd

from .settings import FEATURE_WINDOWS_S, HZ

BANDS = ((0.2, 0.6), (0.6, 1.2), (1.2, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.01))
FFT_WIN = 64


def motion_signals(ax, ay, az, gx, gy, gz):
    acc = np.c_[ax, ay, az].astype(float)
    g = pd.DataFrame(acc).rolling(10 * HZ, min_periods=1).mean().values
    down = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    lin = acc - g
    vert = np.sum(lin * down, axis=1)
    horiz = np.linalg.norm(lin - vert[:, None] * down, axis=1)
    rot = np.linalg.norm(np.c_[gx, gy, gz].astype(float), axis=1)
    return {"vert": vert, "horiz": horiz, "rot": rot}


def _rolling_features(sig):
    out = {}
    for name, x in sig.items():
        s = pd.Series(x)
        change = s.diff().abs()
        for sec in FEATURE_WINDOWS_S:
            w = sec * HZ
            out[f"{name}_mean_{sec}s"] = s.rolling(w, min_periods=1).mean()
            out[f"{name}_std_{sec}s"] = s.rolling(w, min_periods=1).std()
            out[f"{name}_peak_{sec}s"] = s.abs().rolling(w, min_periods=1).max()
            out[f"{name}_hf_{sec}s"] = change.rolling(w, min_periods=1).mean()
    turning = sig["rot"] > 0.08
    ratio = np.where(turning, sig["horiz"] / np.maximum(sig["rot"], 1e-3), np.nan)
    out["turn_speed_5s"] = pd.Series(ratio).clip(0, 60).rolling(5 * HZ, min_periods=1).median()
    out["turning_share_5s"] = pd.Series(turning.astype(float)).rolling(5 * HZ, min_periods=1).mean()
    return pd.DataFrame(out).fillna(0.0)


def _frequency_rows(windows):
    """Vibration energy spread over 0.2-5 Hz, from windows of the last 6.4 s. Road vibration rises in pitch as the car goes faster. Returns name -> value per row, for one signal."""
    freqs = np.fft.rfftfreq(FFT_WIN, d=1.0 / HZ)
    windows = windows - windows.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(windows * np.hanning(FFT_WIN), axis=1)) ** 2
    total = power[:, freqs > 0.2].sum(axis=1) + 1e-9
    out = {}
    for lo, hi in BANDS:
        band = power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1)
        out[f"band_{lo}-{hi}Hz"] = np.log(band + 1e-6)
        out[f"share_{lo}-{hi}Hz"] = band / total
    out["centre_freq"] = (power * freqs).sum(axis=1) / (power.sum(axis=1) + 1e-9)
    return out


def ai_features(acc, gyro):
    """All features, one row per second (samples 0, 10, 20 ...), as a DataFrame."""
    sig = motion_signals(acc[:, 0], acc[:, 1], acc[:, 2], gyro[:, 0], gyro[:, 1], gyro[:, 2])
    f = _rolling_features(sig).iloc[::HZ].reset_index(drop=True)
    rows = np.arange(0, len(acc), HZ)
    extra = {}
    for name, x in sig.items():
        padded = np.r_[np.zeros(FFT_WIN - 1), x]
        for k, v in _frequency_rows(padded[rows[:, None] + np.arange(FFT_WIN)[None, :]]).items():
            extra[f"{name}_{k}"] = v
    return pd.concat([f, pd.DataFrame(extra).iloc[:len(f)].reset_index(drop=True)], axis=1)


def detect_bumps(acc, gyro, factor=6.0, min_jolt=1.5):
    """Pothole or speed bump: a vertical jolt much bigger than the normal vibration of the last 5 s. One True/False per sample."""
    vert = motion_signals(acc[:, 0], acc[:, 1], acc[:, 2], gyro[:, 0], gyro[:, 1], gyro[:, 2])["vert"]
    s = pd.Series(np.abs(vert))
    normal = s.rolling(5 * HZ, min_periods=5).median().shift(1).bfill() + 0.05
    return ((s > factor * normal) & (s > min_jolt)).values


def bumps_per_second(bump):
    """True for a second if a bump fell in its last 10 samples."""
    total = np.r_[0, np.cumsum(bump)]
    ends = np.arange(0, len(bump), HZ) + 1
    return (total[ends] - total[np.maximum(ends - HZ, 0)]) > 0


class LiveFeatures:
    """The same features one sample at a time, with memory bounded by the longest window. push() returns a dict of features when the sample starts a new second, else None."""
    KEEP = max(FEATURE_WINDOWS_S) * HZ + 1

    def __init__(self):
        self.n = 0
        self.acc = np.full((10 * HZ, 3), np.nan)
        self.sig = {k: np.zeros(max(self.KEEP, FFT_WIN)) for k in ("vert", "horiz", "rot")}      # newest last
        self.abs_vert = np.zeros(5 * HZ + 1)
        self.bump_now = 0
        self.early = []
        self.recent_bumps = []

    def _shift(self, a, value):
        a[:-1] = a[1:]
        a[-1] = value

    def _bump(self, vert):
        v = abs(vert)
        n = self.n                                         # rows before this one
        self._shift(self.abs_vert, v)
        if n < 5:                                          # the first rows have no normal level yet, so they wait for row 5's
            self.early.append(v)
            self.recent_bumps.append(False)
        else:
            normal = float(np.median(self.abs_vert[-1 - min(n, 5 * HZ):-1])) + 0.05
            if n == 5:
                self.recent_bumps = [e > 6.0 * normal and e > 1.5 for e in self.early]
            self.recent_bumps.append(v > 6.0 * normal and v > 1.5)
        self.recent_bumps = self.recent_bumps[-HZ:]

    def push(self, acc, gyro):
        n_prev = self.n
        self.acc[:-1] = self.acc[1:]
        self.acc[-1] = acc
        g = self.acc[-min(n_prev + 1, 10 * HZ):].mean(axis=0)
        down = g / max(float(np.linalg.norm(g)), 1e-6)
        lin = np.asarray(acc, float) - g
        vert = float(lin @ down)
        horiz = float(np.linalg.norm(lin - vert * down))
        rot = float(np.linalg.norm(gyro))
        for k, v in (("vert", vert), ("horiz", horiz), ("rot", rot)):
            self._shift(self.sig[k], v)
        self._bump(vert)
        self.n += 1
        if n_prev % HZ:
            return None
        return self._second(n_prev + 1)

    def _second(self, have):
        out = {}
        for name, a in self.sig.items():
            for sec in FEATURE_WINDOWS_S:
                w = a[-min(sec * HZ, have):]
                out[f"{name}_mean_{sec}s"] = w.mean()
                out[f"{name}_std_{sec}s"] = w.std(ddof=1) if len(w) > 1 else 0.0
                out[f"{name}_peak_{sec}s"] = np.abs(w).max()
                d = np.abs(np.diff(a[-min(sec * HZ + 1, have):]))[-min(sec * HZ, have):] if have > 1 else None
                out[f"{name}_hf_{sec}s"] = d.mean() if d is not None and len(d) else 0.0
        rot, horiz = self.sig["rot"][-min(5 * HZ, have):], self.sig["horiz"][-min(5 * HZ, have):]
        turning = rot > 0.08
        ratio = np.clip(horiz[turning] / np.maximum(rot[turning], 1e-3), 0, 60)
        out["turn_speed_5s"] = float(np.median(ratio)) if len(ratio) else 0.0
        out["turning_share_5s"] = float(turning.mean())
        for name, a in self.sig.items():
            w = np.r_[np.zeros(max(FFT_WIN - have, 0)), a[-min(FFT_WIN, have):]]
            for k, v in _frequency_rows(w[None, :]).items():
                out[f"{name}_{k}"] = float(v[0])
        return out

    def bump_in_second(self):
        return any(self.recent_bumps)
