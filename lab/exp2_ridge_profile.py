"""Experiment 2, sample only. Scan frequency / speed ratios: at each ratio, how much does vibration stand out at f = ratio * v?
A wheel harmonic gives a sharp peak at a fixed ratio for a given car. Ratios should repeat across phones in the same car.
The spectrum is flattened (log power minus its local median, minus its mean at that frequency) so that fixed resonances cancel."""
import common
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter

FS, WIN, PAD = common.FS, 4 * common.FS, 8
RATIOS = np.arange(0.1, 3.0, 0.005)
MIN_SPEED, FMIN, FMAX = 4.0, 2.0, 48.0


def flat_spectrogram(vert, n_seconds):
    hann = np.hanning(WIN)
    freqs = np.fft.rfftfreq(WIN * PAD, 1 / FS)
    keep = (freqs >= FMIN) & (freqs <= FMAX)
    rows = []
    for sec in range(4, n_seconds):
        w = np.nan_to_num(vert[(sec - 4) * FS:sec * FS])
        rows.append(np.log(np.abs(np.fft.rfft((w - w.mean()) * hann, WIN * PAD))[keep] ** 2 + 1e-8))
    S = np.array(rows)
    S = S - median_filter(S, size=(1, int(3.0 / (freqs[1] - freqs[0]))), mode="nearest")
    return S - S.mean(0, keepdims=True), freqs[keep]


def profile(pieces):
    total, count = np.zeros(len(RATIOS)), np.zeros(len(RATIOS))
    for vert, v in pieces:
        n = min(len(v), len(vert) // FS)
        S, f = flat_spectrogram(vert, n)
        speed = v[4:n] if False else v[2:n - 2]
        df = f[1] - f[0]
        for t, s in enumerate(speed):
            if not np.isfinite(s) or s < MIN_SPEED:
                continue
            idx = np.round((RATIOS * s - f[0]) / df).astype(int)
            ok = (idx >= 0) & (idx < len(f))
            total[ok] += S[t, idx[ok]]
            count[ok] += 1
    return total / np.maximum(count, 1)


def peaks(p, top=6):
    z = (p - np.median(p)) / (1.4826 * np.median(np.abs(p - np.median(p))) + 1e-9)
    found = [i for i in range(2, len(p) - 2) if p[i] == p[max(i - 8, 0):i + 9].max() and z[i] > 3]
    return [(round(float(RATIOS[i]), 3), round(float(z[i]), 1)) for i in sorted(found, key=lambda i: -z[i])[:top]]


PHONES = ("Galaxy_S10", "iPhone_8_Plus", "Mi_11", "iPhone_15_Pro_Max")
REC = {"VW_Golf": (("Highway", "recording_1"), ("Urban_Road", "recording_1"), ("Expressway", "recording_1")), "VW_Passat": (("Highway", "recording_1"), ("Urban_Road", "recording_1"), ("Expressway", "recording_1"))}
fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True)
row = 0
for car, recs in REC.items():
    for phone in PHONES:
        p = profile([common.sixphone_raw(car, e, r, phone) for e, r in recs])
        print(car, phone, "peaks (ratio, z):", peaks(p), flush=True)
        axes[row].plot(RATIOS, p, lw=0.8, label=phone)
    axes[row].set_title(car + ": same car, different phones", fontsize=9)
    axes[row].legend(fontsize=7)
    row += 1
comma = [("car 1 (b0c9)", 1, ("2018-08-14--10-32-01", "2018-08-17--14-17-47", "2018-08-02--08-34-47")), ("car 2 (99c9)", 3, ("2018-05-13--12-07-39", "2018-05-18--10-58-35", "2018-05-03--09-25-46"))]
for name, chunk, dates in comma:
    p = profile([common.comma_raw(chunk, d) for d in dates])
    print("comma", name, "peaks:", peaks(p), flush=True)
    axes[row].plot(RATIOS, p, lw=0.8, label=name)
axes[row].set_title("comma: two different cars", fontsize=9)
axes[row].legend(fontsize=7)
row += 1
p = profile([common.hk_raw()])
print("Hong Kong peaks:", peaks(p), flush=True)
axes[row].plot(RATIOS, p, lw=0.8)
axes[row].set_title("Hong Kong", fontsize=9)
row += 1
p = profile([common.stride_raw(f"Road Data/Driving Behaviour/{x}") for x in ("1. Aggressive", "2. Aggressive", "5. Slow", "6. Slow")])
print("STRIDE peaks:", peaks(p), flush=True)
axes[row].plot(RATIOS, p, lw=0.8)
axes[row].set_title("Bangladesh STRIDE", fontsize=9)
axes[row].set_xlabel("frequency / speed (1/m)")
fig.tight_layout()
fig.savefig(f"{common.HERE}/out/exp2_ridge.png", dpi=100)
