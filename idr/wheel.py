"""Speed from wheel rotation heard in the accelerometer. Wheels shake the car at v / C Hz and multiples, where C is the tyre circumference.

flat_spectrogram: one spectrum per second from the last WINDOW_S seconds, past data only, with fixed resonances removed.
calibrate:        finds this car's 1 / C from GPS speed before the outage.
comb:             for every candidate speed, how strongly its harmonics show up in one second's spectrum.
"""
import numpy as np
from scipy.ndimage import median_filter

FS, PAD = 100, 8
FMIN, FMAX = 2.0, 48.0
HARMONICS = (1, 2, 3, 4)
RATIO_GRID = np.arange(0.40, 0.65, 0.0025)                 # 1 / circumference: 1.54 to 2.5 m
SPEEDS = np.arange(1.0, 45.0, 0.1)
BACKGROUND_S = 300                                         # the mean spectrum of the last 5 minutes is taken as the fixed resonances


def flat_spectrogram(signal, n_seconds, window_s=4):
    """Rows are seconds from `window_s` on; row i uses the window that ends at second window_s + i."""
    win = window_s * FS
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win * PAD, 1 / FS)
    keep = (freqs >= FMIN) & (freqs <= FMAX)
    rows = [np.log(np.abs(np.fft.rfft((w - w.mean()) * hann, win * PAD))[keep] ** 2 + 1e-8)
            for w in (np.nan_to_num(signal[(s - window_s) * FS:s * FS]) for s in range(window_s, n_seconds))]
    S = np.array(rows, np.float32)
    S -= median_filter(S, size=(1, int(3.0 / (freqs[1] - freqs[0]))), mode="nearest")
    total = np.cumsum(np.r_[np.zeros((1, S.shape[1]), np.float32), S], axis=0)     # running mean of the past: no future data
    start = np.maximum(np.arange(len(S)) - BACKGROUND_S, 0)
    S = S - (total[np.arange(len(S))] - total[start]) / np.maximum(np.arange(len(S)) - start, 1)[:, None]
    return S, freqs[keep]


def comb(S_row, f, ratio, speeds=SPEEDS):
    """Harmonic sum for each candidate speed."""
    df = f[1] - f[0]
    total, count = np.zeros(len(speeds)), np.zeros(len(speeds))
    for k in HARMONICS:
        idx = np.round((k * ratio * speeds - f[0]) / df).astype(int)
        ok = (idx >= 0) & (idx < len(f))
        total[ok] += S_row[idx[ok]]
        count[ok] += 1
    return total / np.maximum(count, 1)


def calibrate(S, f, speed, rows, min_speed=4.0):
    """Best ratio over the given spectrogram rows, whose matching speed is known. Returns ratio, its z score and the scan."""
    rows = rows[np.isfinite(speed[rows]) & (speed[rows] > min_speed)]
    if len(rows) < 30:
        return None, 0.0, None
    df = f[1] - f[0]
    scan = np.zeros(len(RATIO_GRID))
    for j, r in enumerate(RATIO_GRID):
        got = 0.0
        for k in HARMONICS:
            idx = np.round((k * r * speed[rows] - f[0]) / df).astype(int)
            ok = (idx >= 0) & (idx < len(f))
            got += S[rows[ok], idx[ok]].sum() / max(ok.sum(), 1)
        scan[j] = got / len(HARMONICS)
    spread = 1.4826 * np.median(np.abs(scan - np.median(scan))) + 1e-9
    best = int(np.argmax(scan))
    return float(RATIO_GRID[best]), float((scan[best] - np.median(scan)) / spread), scan


class TyreTracker:
    """Speed during an outage from the trees and the wheel rotation in the vibration. Past data only.

    Below GATE the trees are used unchanged, since the wheel signal is too weak there. Above it, a forward filter over speed combines
    the change allowed per second, the trees and the harmonic comb. Calibration runs on GPS speed before the outage;
    if it is not clear (z below Z_MIN) the trees are used for the whole outage.
    """
    GATE, BETA, SIGMA_TREE, SIGMA_STEP, Z_MIN = 15.0, 3.0, 4.0, 1.0, 3.0
    WINDOW = 4
    HISTORY_S = 600
    MEMORY_AGREEMENT = 0.03

    def __init__(self, signal, gps_speed, remembered_ratio=None):
        self.remembered = remembered_ratio                 # this car's ratio from earlier drives, if the app kept it
        self.n = min(len(gps_speed), len(signal) // FS)
        self.S, self.f = flat_spectrogram(signal, self.n, self.WINDOW)
        half = self.WINDOW // 2
        self.gps_mid = np.asarray(gps_speed[half:self.n - half], float)[:len(self.S)]
        self.cal = {}
        self.kernel = np.exp(-0.5 * (np.arange(-40, 41) * 0.1 / self.SIGMA_STEP) ** 2)

    def ratio(self, second):
        """Calibration as known at this second, refreshed once a minute."""
        key = second // 60
        if key not in self.cal:
            last = min(key * 60 - self.WINDOW, len(self.S))
            found = calibrate(self.S, self.f, self.gps_mid, np.arange(max(last - self.HISTORY_S, 0), max(last, 0))) if last > 30 else (None, 0.0, None)
            fresh = found[0] if found[1] >= self.Z_MIN else None
            if self.remembered is not None and (fresh is None or abs(fresh / self.remembered - 1) > self.MEMORY_AGREEMENT):
                fresh = self.remembered                    # a false peak, or nothing clear: the car's tyres have not changed that much
            self.cal[key] = (fresh, found[1])
        return self.cal[key][0]

    def start(self, second, v0):
        return dict(ratio=self.ratio(second), second=second, p=np.exp(-0.5 * ((SPEEDS - v0) / 0.5) ** 2))

    def step(self, state, second, tree):
        """Speed for this second, given the trees' value for it."""
        if state["ratio"] is None:
            return tree
        p = state["p"]
        if SPEEDS @ (p / p.sum()) < self.GATE and tree < self.GATE:
            state["p"] = np.exp(-0.5 * ((SPEEDS - tree) / 1.0) ** 2)
            return tree
        p = np.convolve(p, self.kernel, "same") * np.exp(-0.5 * ((SPEEDS - tree) / self.SIGMA_TREE) ** 2)
        row = second - self.WINDOW
        if 0 <= row < len(self.S):
            p = p * np.exp(self.BETA * np.clip(comb(self.S[row], self.f, state["ratio"]), -3, 3))
        p /= p.sum()
        state["p"] = p
        return float(SPEEDS @ p)


class LiveTyreTracker(TyreTracker):
    """The same tracker, with the spectrogram growing one second at a time."""

    def __init__(self, remembered_ratio=None):
        self.remembered = remembered_ratio
        self.cal = {}
        self.kernel = np.exp(-0.5 * (np.arange(-40, 41) * 0.1 / self.SIGMA_STEP) ** 2)
        win = self.WINDOW * FS
        self.hann = np.hanning(win)
        freqs = np.fft.rfftfreq(win * PAD, 1 / FS)
        self.keep = (freqs >= FMIN) & (freqs <= FMAX)
        self.f = freqs[self.keep]
        self.med = int(3.0 / (freqs[1] - freqs[0]))
        self._S = np.zeros((3600, int(self.keep.sum())), np.float32)
        self.S = self._S[:0]
        self.total = [np.zeros(int(self.keep.sum()), np.float32)]      # running total of the flattened rows, for the past mean
        self.buffer = np.zeros(win)
        self.have = 0
        self.gps = []
        self.seconds = 0

    @property
    def gps_mid(self):
        half = self.WINDOW // 2
        return np.asarray(self.gps[half:], float)

    def add_samples(self, samples):
        """Vibration samples at FS Hz, in time order."""
        samples = np.asarray(samples, float)
        if len(samples) >= len(self.buffer):
            self.buffer = samples[-len(self.buffer):].copy()
        elif len(samples):
            self.buffer = np.r_[self.buffer[len(samples):], samples]
        self.have += len(samples)

    def add_second(self, second, gps_speed):
        """Call at the start of each second, after the vibration up to that moment has been added."""
        self.gps.append(float(gps_speed))
        self.seconds = second
        if second < self.WINDOW:
            return
        w = np.nan_to_num(self.buffer)
        row = np.log(np.abs(np.fft.rfft((w - w.mean()) * self.hann, len(w) * PAD))[self.keep] ** 2 + 1e-8).astype(np.float32)
        row = row - median_filter(row, size=self.med, mode="nearest")
        i = len(self.S)
        start = max(i - BACKGROUND_S, 0)
        flat = row - (self.total[i] - self.total[start]) / max(i - start, 1)
        self.total.append(self.total[-1] + row)
        if i >= len(self._S):
            self._S = np.vstack([self._S, np.zeros_like(self._S)])
        self._S[i] = flat
        self.S = self._S[:i + 1]
