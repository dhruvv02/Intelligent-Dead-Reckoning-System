"""Does a small CNN on the raw vibration beat or help the trees? Each usual-mount ride is tested with models that never saw it. It reads a spectrogram of the last 8 s (vibration along and across gravity, 64 frequency bins) and estimates speed. usage: python3 speed_cnn_lab.py ALL_RIDES DATA.pkl"""
import glob
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE)]
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import torch
from torch import nn

import config
from idr.models import load_models
from train_vehicle import fit, push_series, stretches, usual_mount

torch.set_num_threads(4)
folders, data = sys.argv[1], sys.argv[2]
R = [r for r in pickle.load(open(data, "rb")) if usual_mount(r)]
columns = load_models(config.OUT / "trees_final.pkl").columns
N, FS, BINS, HISTORY = 1024, 512, 64, 8
freqs = np.fft.rfftfreq(N, 1 / FS)
edges = np.geomspace(2, 248, BINS + 1)
groups = [np.flatnonzero((freqs >= a) & (freqs < b)) for a, b in zip(edges[:-1], edges[1:])]
groups = [g if len(g) else np.array([np.argmin(np.abs(freqs - a))]) for g, a in zip(groups, edges[:-1])]
hann = np.hanning(N)


def spectrogram(r):
    d = pd.read_csv(f"{folders}/{r['name']}/TotalAcceleration.csv").dropna().drop_duplicates("time").sort_values("time")
    y = pd.read_csv(f"{folders}/{r['name']}/Gyroscope.csv", usecols=["time"], nrows=1)
    t0 = max(d.time.iloc[0], y.time.iloc[0])
    ta, a = (d.time.values - t0) / 1e9, d[["x", "y", "z"]].values.astype(float)
    n = len(r["F"])
    S = np.zeros((n, 2, BINS), np.float32)
    for s in range(2, n):
        grid = s - 2.0 + np.arange(N) / FS
        i0, i1 = np.searchsorted(ta, s - 10.0), np.searchsorted(ta, float(s))
        if i1 - i0 < FS:
            continue
        g = a[i0:i1].mean(0)
        down = g / np.linalg.norm(g)
        lin = np.c_[[np.interp(grid, ta, a[:, k]) for k in range(3)]].T - g
        vert = lin @ down
        across = np.linalg.norm(lin - vert[:, None] * down, axis=1)
        for c, sig in enumerate((vert, across)):
            P = np.abs(np.fft.rfft((sig - sig.mean()) * hann)) ** 2
            S[s, c] = [np.log(P[idx].mean() + 1e-8) for idx in groups]
    return S


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 16, (5, 3), padding=(2, 1)), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 1)),
                                  nn.Conv2d(16, 32, (5, 3), padding=(2, 1)), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 2)))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.3), nn.Linear(48 * 8, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.conv(x)).squeeze(1)


def windows(S, secs):
    return np.stack([S[max(s - HISTORY + 1, 0):s + 1] if s + 1 >= HISTORY else np.r_[np.repeat(S[:1], HISTORY - s - 1, 0), S[:s + 1]] for s in secs]).transpose(0, 2, 3, 1)


for r in R:
    r["S"] = spectrogram(r)
print("spectrograms ready", flush=True)
rows = []
for k, r in enumerate(R):
    pool = [q for q in R if q is not r]
    X = np.concatenate([windows(q["S"], np.flatnonzero(np.isfinite(q["v"]) & (np.arange(len(q["v"])) >= HISTORY + 2))) for q in pool])
    y = np.concatenate([q["v"][np.flatnonzero(np.isfinite(q["v"]) & (np.arange(len(q["v"])) >= HISTORY + 2))] for q in pool]).astype(np.float32)
    mean, sd = X.mean((0, 2, 3), keepdims=True), X.std((0, 2, 3), keepdims=True) + 1e-3
    X = torch.from_numpy((X - mean) / sd)
    Y = torch.from_numpy(y)
    torch.manual_seed(0)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    for epoch in range(25):
        net.train()
        order = torch.randperm(len(X))
        for b in range(0, len(X), 64):
            i = order[b:b + 64]
            loss = nn.functional.smooth_l1_loss(net(X[i]), Y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    axis, change, absolute = fit(pool, columns)
    z = np.c_[r["F"][:, [r["columns"].index(c) for c in columns]], r["H"]].astype(np.float32)
    c, v = push_series(r, axis), r["v"]
    all_secs = np.arange(len(v))
    with torch.no_grad():
        C = net(torch.from_numpy((windows(r["S"], all_secs) - mean) / sd)).numpy()
    A = absolute.predict(z)
    for L in (15, 30):
        for s, e in stretches(v, L + 1):
            for a in range(s, e - L, 5):
                if v[a] <= 2 or a < HISTORY:
                    continue
                t = np.arange(a + 1, a + 1 + L)
                row = np.c_[z[t], z[t] - z[a], np.full(L, v[a]), t - a, c[t] - c[a]].astype(np.float32)
                tree = np.clip(v[a] + np.mean([m.predict(row) for m in change], axis=0), 0, None)
                final = np.clip(.7 * tree + .3 * (v[a] + A[t] - A[a]), 0, None)
                cnn = np.clip(v[a] + C[t] - C[a], 0, None)
                mix = np.clip(.7 * tree + .3 * cnn, 0, None)
                triple = np.clip(.6 * tree + .2 * (v[a] + A[t] - A[a]) + .2 * cnn, 0, None)
                truth = v[t]
                for name, p in (("CNN alone, from the known start", cnn), ("trees + acceleration + absolute (now)", final), ("trees + acceleration + CNN 30%", mix), ("all three", triple)):
                    rows.append((name, L, r["name"][-8:], abs(p.sum() - truth.sum()), truth.sum(), np.abs(p - truth).mean()))
    print("done", r["name"][-8:], flush=True)
d = pd.DataFrame(rows, columns=["model", "L", "ride", "e", "d", "s"])
print(d.groupby(["model", "L"]).apply(lambda g: pd.Series(dict(error_pct=100 * g.e.sum() / g.d.sum(), speed_kmh=g.s.mean() * 3.6, n=len(g))), include_groups=False).round(1).to_string())
print(d[d.L == 30].groupby(["ride", "model"]).apply(lambda g: 100 * g.e.sum() / max(g.d.sum(), 1), include_groups=False).unstack().round(1).to_string())
