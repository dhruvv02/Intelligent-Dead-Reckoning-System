"""Vibration features for the phone: computed at the start of each second from raw accelerometer samples, in a form the phone repeats exactly (see live/VibrationFeatures.kt).
Gravity is the mean of the last 10 s. The last 2 s of samples go on a regular 512 Hz grid, so a small change in the sensor's rate does not matter. Vibration along gravity and across it, as log power in bands up to 248 Hz."""
import numpy as np

FS = 512
N = 1024
BANDS = ((2, 5), (5, 10), (10, 20), (20, 35), (35, 50), (50, 80), (80, 120), (120, 160), (160, 200), (200, 248))
NAMES = [f"{sig}_{lo}_{hi}" for sig in ("vert", "across") for lo, hi in BANDS]


BINS = 64
_freqs = np.fft.rfftfreq(N, 1 / FS)
_edges = np.geomspace(2, 248, BINS + 1)
GROUPS = []                                # first bin and how many, for each of the CNN's 64 frequency bins
for _a, _b in zip(_edges[:-1], _edges[1:]):
    _i = np.flatnonzero((_freqs >= _a) & (_freqs < _b))
    GROUPS.append((int(_i[0]), len(_i)) if len(_i) else (int(np.argmin(np.abs(_freqs - _a))), 1))


def second_features(ta, a, end_s, spectrum=None):
    """Times in seconds. Uses samples before end_s only."""
    grid = end_s - 2.0 + np.arange(N) / FS
    i0, i1 = np.searchsorted(ta, end_s - 10.0), np.searchsorted(ta, end_s)
    if i1 - i0 < FS or ta[0] > grid[0]:
        return None
    g = a[i0:i1].mean(0)
    size = np.linalg.norm(g)
    if size < 1e-6:
        return None
    down = g / size
    lin = np.c_[[np.interp(grid, ta, a[:, k]) for k in range(3)]].T - g
    vert = lin @ down
    across = np.linalg.norm(lin - vert[:, None] * down, axis=1)
    freqs = np.fft.rfftfreq(N, 1 / FS)
    hann = np.hanning(N)
    out = []
    for c, sig in enumerate((vert, across)):
        P = np.abs(np.fft.rfft((sig - sig.mean()) * hann)) ** 2
        out += [np.log(P[(freqs >= lo) & (freqs < hi)].mean() + 1e-8) for lo, hi in BANDS]
        if spectrum is not None:
            spectrum[c] = [np.log(P[s:s + n].mean() + 1e-8) for s, n in GROUPS]
    return np.array(out, np.float32)
