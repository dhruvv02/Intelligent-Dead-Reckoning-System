"""Experiment 13, sample only. Can the wheel signal work below 15 m/s with better processing? Scored by how well the comb finds the true speed
within +-3 m/s: chance gives MAE 1.5 and 33 % within 1 m/s. The ratio is taken from the whole recording here, to test the signal rather than calibration.
Variants: spectral flatten width, number of harmonics, window length, and all four motion channels against vertical only."""
import common
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

FS, PAD = 100, 8
SPEEDS = np.arange(1.0, 30.0, 0.1)


def spectrogram(x, n, window, flatten):
    win = window * FS
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win * PAD, 1 / FS)
    keep = (freqs >= 1.0) & (freqs <= 48.0)
    S = np.array([np.log(np.abs(np.fft.rfft((w - w.mean()) * hann, win * PAD))[keep] ** 2 + 1e-8) for w in (np.nan_to_num(x[(s - window) * FS:s * FS]) for s in range(window, n))], np.float32)
    if flatten:
        S = S - median_filter(S, size=(1, max(int(flatten / (freqs[1] - freqs[0])), 3)), mode="nearest")
    return S - S.mean(0, keepdims=True), freqs[keep]


def score(S, f, v, ratio, harmonics, offset):
    df = f[1] - f[0]
    out = []
    for t in range(len(S)):
        s = v[t + offset]
        if not 3 <= s < 25 or not np.isfinite(s):
            continue
        near = SPEEDS[np.abs(SPEEDS - s) <= 3.0]
        c = np.zeros(len(near))
        for k in harmonics:
            i = np.round((k * ratio * near - f[0]) / df).astype(int)
            i = np.clip(i, 0, len(f) - 1)
            c += S[t, i]
        out.append((s, near[np.argmax(c)]))
    return out


RATIO = {"VW_Golf": 0.515, "VW_Passat": 0.488}
R = []
for car in RATIO:
    for rec in ("recording_1", "recording_2", "recording_3"):
        for phone in ("Mi_11", "iPhone_8_Plus"):
            try:
                with np.load(f"{common.T7}/raw100/{car}__Urban_Road__{rec}__{phone}.npz") as z:
                    x, v = z["x"], z["v"]
            except FileNotFoundError:
                continue
            n = min(len(v), len(x) // FS)
            for window in (2, 4):
                for flatten in (0.0, 1.0, 3.0):
                    specs = {c: spectrogram(x[:, c], n, window, flatten) for c in range(4)}
                    f = specs[0][1]
                    combined = sum(specs[c][0] / np.maximum(specs[c][0].std(0, keepdims=True), 1e-3) for c in range(4)) / 4 * np.mean([specs[c][0].std() for c in range(4)])
                    for label, S in (("vertical", specs[0][0]), ("horizontal", specs[1][0]), ("rotation", specs[3][0]), ("all 4", combined)):
                        for hs, name in (((1, 2, 3, 4), "h1-4"), ((1, 2, 3, 4, 5, 6, 7, 8), "h1-8"), ((2, 4, 6), "even")):
                            for s, e in score(S, f, v, RATIO[car], hs, window // 2):
                                R.append((window, flatten, label, name, s, e))
            print("done", car, rec, phone, flush=True)
r = pd.DataFrame(R, columns=["window", "flatten", "channel", "harm", "v", "est"])
r["err"] = (r.est - r.v).abs()
r["band"] = pd.cut(r.v, [3, 6, 9, 12, 15, 20, 25])
out = r.groupby(["window", "flatten", "channel", "harm", "band"], observed=True).err.agg(mae="mean", w1=lambda e: 100 * (e < 1).mean(), n="size").reset_index()
out.to_csv(f"{common.HERE}/out/exp13.csv", index=False)
pd.set_option("display.width", 200, "display.max_rows", 200)
print(out[out.band.astype(str) == "(9, 12]"].sort_values("w1", ascending=False).head(10).round(2).to_string())
best = out[out.band.astype(str) == "(9, 12]"].sort_values("w1", ascending=False).iloc[0]
print("\nbest setup at 9-12 m/s, by band:", best[["window", "flatten", "channel", "harm"]].to_dict())
q = out[(out.window == best.window) & (out.flatten == best.flatten) & (out.channel == best.channel) & (out.harm == best.harm)]
print(q[["band", "mae", "w1", "n"]].round(2).to_string())
print("\nchance: MAE 1.5, within 1 m/s 33 %")
print(out.pivot_table(index=["channel"], columns="band", values="w1", aggfunc="max", observed=True).round(1).to_string())
