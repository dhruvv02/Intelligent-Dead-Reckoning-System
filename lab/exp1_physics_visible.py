"""Experiment 1, sample only. Do wheelbase echoes and tyre harmonics show up in phone vibration at all?
For each speed band: the average autocorrelation of 4 s windows (a wheelbase echo gives a ridge at delay = L / v) and the average spectrum
(tyre rotation gives a ridge at f = v / (2 pi r), about v / 1.95 Hz)."""
import common
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FS, WIN = common.FS, 4 * common.FS
BANDS = np.arange(2, 36, 2.0)
MAX_LAG = int(1.5 * FS)


def maps(pieces):
    ac, psd, n = np.zeros((len(BANDS) - 1, MAX_LAG)), np.zeros((len(BANDS) - 1, WIN // 2 + 1)), np.zeros(len(BANDS) - 1)
    hann = np.hanning(WIN)
    for vert, v in pieces:
        vert = np.nan_to_num(vert)
        for sec in range(4, min(len(v), len(vert) // FS), 2):
            s = v[sec - 2]
            if not np.isfinite(s):
                continue
            b = np.searchsorted(BANDS, s) - 1
            if not 0 <= b < len(n):
                continue
            w = vert[(sec - 4) * FS:sec * FS]
            w = w - w.mean()
            energy = w @ w
            if energy < 1e-6:
                continue
            spec = np.fft.rfft(w * hann, 2 * WIN)
            r = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * WIN)) ** 2)[:MAX_LAG]
            ac[b] += r / r[0]
            p = np.abs(spec[::2]) ** 2
            psd[b] += np.log(p + 1e-8)
            n[b] += 1
    keep = n > 0
    ac[keep] /= n[keep, None]
    psd[keep] /= n[keep, None]
    return ac, psd, n


SETS = {
    "VW Golf": [common.sixphone_raw("VW_Golf", e, r, "Galaxy_S10") for e, r in (("Highway", "recording_1"), ("Urban_Road", "recording_1"), ("Urban_Road", "recording_2"), ("Expressway", "recording_1"))],
    "VW Passat": [common.sixphone_raw("VW_Passat", e, r, "Galaxy_S10") for e, r in (("Highway", "recording_1"), ("Urban_Road", "recording_1"), ("Urban_Road", "recording_2"))],
    "comma RAV4/Civic": [common.comma_raw(1, d) for d in ("2018-08-14--10-32-01", "2018-08-17--14-17-47", "2018-07-29--12-02-42")],
    "Hong Kong": [common.hk_raw()],
    "Bangladesh STRIDE": [common.stride_raw(f"Road Data/Driving Behaviour/{x}") for x in ("2. Aggressive", "5. Slow", "6. Slow")],
}
fig, axes = plt.subplots(2, len(SETS), figsize=(4.2 * len(SETS), 7.5), squeeze=False)
mids = (BANDS[:-1] + BANDS[1:]) / 2
for k, (name, pieces) in enumerate(SETS.items()):
    ac, psd, n = maps(pieces)
    lags, freqs = np.arange(MAX_LAG) / FS, np.fft.rfftfreq(WIN, 1 / FS)
    ok = n >= 20
    print(f"{name}: windows per band {n.astype(int).tolist()}")
    # wheelbase score: how much does the echo at L/v stand out, for the L that fits best?
    best = []
    for L in np.arange(1.5, 4.01, 0.1):
        lag = np.round(L / mids * FS).astype(int)
        vals = [ac[b, lag[b]] - np.median(ac[b, max(lag[b] - 15, 1):lag[b] + 15]) for b in np.where(ok)[0] if 8 < lag[b] < MAX_LAG - 15]
        best.append((np.mean(vals) if vals else 0.0, L))
    print("   best wheelbase fit: echo contrast %.4f at L = %.1f m" % max(best))
    a = axes[0, k]
    a.imshow(np.clip(ac[ok], -0.15, 0.15), aspect="auto", origin="lower", extent=[0, 1.5, mids[ok][0], mids[ok][-1]], cmap="RdBu_r")
    x = np.linspace(0.08, 1.5, 100)
    a.plot(x, 2.7 / x, "k--", lw=1)
    a.set_ylim(mids[ok][0], mids[ok][-1])
    a.set_title(name + "\nautocorrelation; dashed: L = 2.7 m", fontsize=9)
    a.set_xlabel("delay (s)")
    a.set_ylabel("speed (m/s)")
    a = axes[1, k]
    a.imshow(psd[ok] - psd[ok].mean(0, keepdims=True), aspect="auto", origin="lower", extent=[0, 50, mids[ok][0], mids[ok][-1]], cmap="magma", vmin=-2, vmax=3)
    y = np.linspace(mids[ok][0], mids[ok][-1], 50)
    a.plot(y / 1.95, y, "w--", lw=1)
    a.set_title("spectrum; dashed: tyre rotation", fontsize=9)
    a.set_xlabel("frequency (Hz)")
    a.set_ylabel("speed (m/s)")
fig.tight_layout()
fig.savefig(f"{common.HERE}/out/exp1_physics.png", dpi=110)
print("saved")
