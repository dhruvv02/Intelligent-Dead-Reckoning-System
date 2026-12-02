"""Trains the speed model for one vehicle from its own rides and writes it for the phone. From a known speed at the anchor, it predicts speed after it, from three things:
how the 89 features and raw vibration have changed, forward acceleration added up since the anchor (physics, strongest in hard acceleration and braking), a model of speed itself, and a small CNN reading a spectrogram of the last 8 s. Alone the CNN is worse than the trees, but as a 20% vote it helps.
usage: python3 train_vehicle.py DATA.pkl OUT.bin [ride name fragment to leave out]"""
import pickle
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE)]
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from torch import nn

import config
from export_forest import tree_bytes
from idr.models import load_models
import vibration

SIGMA = 1.5                                # m/s: how far to trust it, about the mean error on rides it never saw
MOUNT = (0.0, 9.3, 2.97)                   # gravity in the phone's axes in the usual holder
ENSEMBLE, ABSOLUTE_WEIGHT, CNN_WEIGHT = 5, 0.2, 0.2
HISTORY = 8
SLOW_GRAVITY_ROWS = 600


def stretches(v, n):
    ok = np.isfinite(v)
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n]


def usual_mount(r):
    """Vibration depends on how the phone sits, so only rides with the usual mount teach the model."""
    g = np.array(r["up"], float)
    m = np.array(MOUNT)
    return g @ m / (np.linalg.norm(g) * np.linalg.norm(m)) > np.cos(np.radians(25))


def linear(r):
    a = r["acc10"].astype(float)
    return a - pd.DataFrame(a).rolling(SLOW_GRAVITY_ROWS, min_periods=1).mean().values


def forward_axis(rides):
    """Which way is forward in the phone's axes, from GPS speed changes. It is the same mount, so one axis fits all these rides."""
    X, y = [], []
    for r in rides:
        lin = linear(r)
        n = min(len(r["v"]), len(lin) // 10)
        m = np.array([lin[s * 10 - 20:s * 10 + 20].mean(0) if s >= 2 and s * 10 + 20 <= len(lin) else [np.nan] * 3 for s in range(n)])
        dv = ((np.r_[r["v"][2:], [np.nan, np.nan]] - np.r_[[np.nan, np.nan], r["v"][:-2]]) / 4)[:n]
        ok = np.isfinite(dv) & np.isfinite(m).all(1)
        X.append(m[ok]); y.append(dv[ok])
    return np.linalg.lstsq(np.vstack(X), np.concatenate(y), rcond=None)[0]


def push_series(r, axis):
    c = np.cumsum(np.nan_to_num(linear(r) @ axis)) / 10
    return c[np.minimum(np.arange(len(r["F"])) * 10, len(c) - 1)].astype(np.float32)


def fit(rides, columns):
    axis = forward_axis(rides)
    rng = np.random.default_rng(0)
    X, y, Z, V = [], [], [], []
    for r in rides:
        z = np.c_[r["F"][:, [r["columns"].index(c) for c in columns]], r["H"]].astype(np.float32)
        c, v = push_series(r, axis), r["v"]
        ok = np.isfinite(v)
        Z.append(z[ok]); V.append(v[ok])
        for s, e in stretches(v, 8):
            for a in range(s, e - 2, 2):
                ts = np.arange(a + 1, min(a + 41, e))
                if len(ts) > 8:
                    ts = np.sort(rng.choice(ts, 8, replace=False))
                X.append(np.c_[z[ts], z[ts] - z[a], np.full(len(ts), v[a]), ts - a, c[ts] - c[a]].astype(np.float32))
                y.append(v[ts] - v[a])
    X, y = np.vstack(X), np.concatenate(y)
    change = [HGB(max_iter=250, learning_rate=.05, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=2.0, random_state=s, max_features=.6).fit(X, y) for s in range(ENSEMBLE)]
    absolute = HGB(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0, random_state=0).fit(np.vstack(Z), np.concatenate(V))
    return axis, change, absolute


class Net(nn.Module):
    """Small on purpose: the phone runs it once a second, in plain Kotlin."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 16, (5, 3), padding=(2, 1)), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 1)),
                                  nn.Conv2d(16, 32, (5, 3), padding=(2, 1)), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 2)))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.3), nn.Linear(48 * 8, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.conv(x)).squeeze(1)


def windows(S, secs):
    """Channels, frequency bins, the last 8 s in time order. Before 8 s, the first second is repeated."""
    return np.stack([S[s - HISTORY + 1:s + 1] if s + 1 >= HISTORY else np.r_[np.repeat(S[:1], HISTORY - s - 1, 0), S[:s + 1]] for s in secs]).transpose(0, 2, 3, 1)


def fit_cnn(rides):
    secs = [np.flatnonzero(np.isfinite(r["v"]) & (np.arange(len(r["v"])) >= HISTORY + 2)) for r in rides]
    X = np.concatenate([windows(r["S"], s) for r, s in zip(rides, secs)])
    y = np.concatenate([r["v"][s] for r, s in zip(rides, secs)]).astype(np.float32)
    mean, sd = X.mean((0, 2, 3), keepdims=True), X.std((0, 2, 3), keepdims=True) + 1e-3
    Xt, Yt = torch.from_numpy((X - mean) / sd), torch.from_numpy(y)
    torch.manual_seed(0)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    for _ in range(25):
        net.train()
        order = torch.randperm(len(Xt))
        for b in range(0, len(Xt), 64):
            i = order[b:b + 64]
            loss = nn.functional.smooth_l1_loss(net(Xt[i]), Yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean.ravel(), sd.ravel()


def cnn_bytes(net, mean, sd):
    b = bytearray(struct.pack("<2f2f", *mean, *sd))
    for start, count in vibration.GROUPS:
        b += struct.pack("<HH", start, count)
    state = net.state_dict()

    def put(name):
        nonlocal b
        b += state[name].numpy().astype("<f4").tobytes()

    for conv, bn in (("conv.0", "conv.1"), ("conv.4", "conv.5"), ("conv.8", "conv.9")):
        put(conv + ".weight"); put(conv + ".bias")
        put(bn + ".weight"); put(bn + ".bias"); put(bn + ".running_mean"); put(bn + ".running_var")
    for linear in ("head.2", "head.4"):
        put(linear + ".weight"); put(linear + ".bias")
    return bytes(b)


def forest_bytes(m):
    b = bytearray(struct.pack("<dH", float(np.ravel(m._baseline_prediction)[0]), len(m._predictors)))
    for it in m._predictors:
        count, data = tree_bytes(it[0].nodes)
        b += struct.pack("<H", count) + data
    return bytes(b)


if __name__ == "__main__":
    R = pickle.load(open(sys.argv[1], "rb"))
    out = sys.argv[2]
    leave = sys.argv[3] if len(sys.argv) > 3 else None
    columns = load_models(config.OUT / "trees_final.pkl").columns
    used = [r for r in R if usual_mount(r) and not (leave and leave in r["name"])]
    axis, change, absolute = fit(used, columns)
    torch.set_num_threads(2)
    net, mean, sd = fit_cnn(used)
    b = bytearray(b"IDRV3")
    b += struct.pack("<HHf3f3ffff", len(columns), len(vibration.NAMES), SIGMA, *MOUNT, *axis, ABSOLUTE_WEIGHT, CNN_WEIGHT, SLOW_GRAVITY_ROWS)
    b += struct.pack("<B", len(change))
    for m in change:
        b += forest_bytes(m)
    b += forest_bytes(absolute)
    b += cnn_bytes(net, mean, sd)
    if len(sys.argv) > 4:                  # a check for the phone's code: real spectrograms and what the network says about them
        r = used[-1]
        secs = np.array([20, 60, 100, 140, 5])
        X = windows(r["S"], secs)
        with torch.no_grad():
            said = net(torch.from_numpy((X - mean[None, :, None, None]) / sd[None, :, None, None])).numpy()
        import gzip
        gzip.open(sys.argv[4], "wb").write(struct.pack("<i", len(secs)) + X.astype("<f4").tobytes() + said.astype("<f4").tobytes())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(bytes(b))
    print(out, len(b), "bytes from", len(used), "rides, axis", np.round(axis, 3).tolist())
