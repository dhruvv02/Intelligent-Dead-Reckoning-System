"""Experiment 12, sample only. At low speed the engine turns far faster than the wheels. Do engine lines show in 400 Hz Android vibration, with a slope per gear?
Top: spectrum against speed for slow driving. Bottom: spectrum against engine rpm from the dongle, to check which lines are the engine."""
import glob
import common
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = f"{common.T7}"
FS, WIN = 400, 800
SPEED_BINS = np.arange(0, 22, 1.0)
RPM_BINS = np.arange(600, 4000, 100.0)


def load(car, env, rec, phone):
    folder = f"{ROOT}/{car}/{env}/{rec}"
    d = pd.read_csv(f"{folder}/{phone}/TotalAcceleration.csv", usecols=["time", "x", "y", "z"]).dropna().drop_duplicates("time").sort_values("time")
    t = d.time.values.astype(float) / 1e9
    t0 = t[0]
    grid, vert, _ = _vert(t - t0, d[["x", "y", "z"]].values.astype(float))
    truth = pd.read_csv(sorted(glob.glob(f"{folder}/Ground_Truth/*truth_RTK.csv"))[0], usecols=["time_unix_ns", "speed_kmh"], low_memory=False).dropna()
    secs = np.arange(int(grid[-1]))
    v = np.interp(t0 + secs, truth.time_unix_ns.values / 1e9, truth.speed_kmh.values / 3.6)
    rpm = np.full(len(secs), np.nan)
    for f in glob.glob(f"{folder}/OBD-II/*"):
        if f.endswith(".csv"):
            o = pd.read_csv(f, low_memory=False)
            cols = [c for c in o.columns if "rpm" in c.lower()]
            tc = [c for c in o.columns if "time" in c.lower()]
            if cols and tc:
                x = o[[tc[0], cols[0]]].dropna()
                tt = x[tc[0]].values.astype(float)
                tt = tt / 1e9 if tt[0] > 1e15 else tt
                rpm = np.interp(t0 + secs, tt, x[cols[0]].values)
                break
    return vert, v, rpm


def _vert(t, a):
    grid = np.arange(t[0], t[-1], 1.0 / FS)
    A = np.c_[[np.interp(grid, t, a[:, i]) for i in range(3)]].T
    g = pd.DataFrame(A).rolling(10 * FS, min_periods=FS, center=True).mean().bfill().ffill().values
    down = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    linear = A - g
    v = (linear * down).sum(1)
    return grid, v, None


pieces = {"Golf": [load("VW_Golf", "Urban_Road", "recording_1", "Mi_11"), load("VW_Golf", "Urban_Road", "recording_2", "Mi_11")], "Passat": [load("VW_Passat", "Urban_Road", "recording_1", "Mi_11"), load("VW_Passat", "Urban_Road", "recording_2", "Mi_11")]}
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
hann = np.hanning(WIN)
freqs = np.fft.rfftfreq(WIN, 1 / FS)
for k, (name, ps) in enumerate(pieces.items()):
    Ms, Ns = np.zeros((len(SPEED_BINS) - 1, len(freqs))), np.zeros(len(SPEED_BINS) - 1)
    Mr, Nr = np.zeros((len(RPM_BINS) - 1, len(freqs))), np.zeros(len(RPM_BINS) - 1)
    for vert, v, rpm in ps:
        print(name, "seconds", len(v), "rpm known", round(float(np.isfinite(rpm).mean()), 2), "rpm median", np.nanmedian(rpm), flush=True)
        for s in range(2, len(v) - 1):
            w = vert[(s - 2) * FS:s * FS]
            if len(w) < WIN:
                continue
            P = np.log(np.abs(np.fft.rfft((w - w.mean()) * hann)) ** 2 + 1e-8)
            b = np.searchsorted(SPEED_BINS, v[s - 1]) - 1
            if 0 <= b < len(Ns):
                Ms[b] += P
                Ns[b] += 1
            if np.isfinite(rpm[s - 1]):
                b = np.searchsorted(RPM_BINS, rpm[s - 1]) - 1
                if 0 <= b < len(Nr):
                    Mr[b] += P
                    Nr[b] += 1
    ok = Ns > 10
    A = Ms[ok] / Ns[ok, None]
    axes[0, k].imshow(A - A.mean(0, keepdims=True), aspect="auto", origin="lower", extent=[0, 200, SPEED_BINS[:-1][ok][0], SPEED_BINS[:-1][ok][-1]], cmap="magma", vmin=-1.5, vmax=2.5)
    axes[0, k].set_title(f"{name}: spectrum against speed, slow driving")
    axes[0, k].set_xlabel("Hz")
    axes[0, k].set_ylabel("m/s")
    ok = Nr > 10
    if ok.sum() > 3:
        A = Mr[ok] / Nr[ok, None]
        axes[1, k].imshow(A - A.mean(0, keepdims=True), aspect="auto", origin="lower", extent=[0, 200, RPM_BINS[:-1][ok][0], RPM_BINS[:-1][ok][-1]], cmap="magma", vmin=-1.5, vmax=2.5)
        y = np.linspace(RPM_BINS[:-1][ok][0], RPM_BINS[:-1][ok][-1], 50)
        for order in (1, 2, 4):
            axes[1, k].plot(y / 60 * order, y, "w--", lw=0.7)
    axes[1, k].set_title(f"{name}: spectrum against rpm; dashed: orders 1, 2, 4")
    axes[1, k].set_xlabel("Hz")
    axes[1, k].set_ylabel("rpm")
fig.tight_layout()
fig.savefig(f"{common.HERE}/out/exp12_engine.png", dpi=100)
print("saved")
