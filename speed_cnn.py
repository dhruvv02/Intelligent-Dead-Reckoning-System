"""Speed from raw 100 Hz sensor waveforms: a 1-D CNN, tested on the car it did not train on.

Input: the last 8 s of four mount-independent channels (vertical and horizontal acceleration, yaw rate, other rotation).
Augmentation: a random gain per channel, because vibration strength differs between phones and mounts, and a mirrored yaw.
In an outage only the change since the start is used: v0 + cnn(t) - cnn(t0), as with the trees.

usage: python3 speed_cnn.py train VW_Golf     trains on the other car, saves out/cnn_without_VW_Golf.pt
       python3 speed_cnn.py compare           compares with the trees on both cars
       python3 speed_cnn.py embed             saves the CNN's last hidden layer for own-car fitting
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import config

RAW = "/Volumes/T7/idr_data/raw100"
FS, WINDOW_S, OUT_S = 100, 8, 120
LENGTHS = (30, 60, 120)
N = WINDOW_S * FS


def load(cars):
    files = {}
    for path in sorted(glob.glob(f"{RAW}/[!.]*.npz")):
        key = os.path.basename(path)[:-4]
        if key.split("__")[0] in cars:
            with np.load(path) as z:
                files[key] = {"x": z["x"], "v": z["v"]}
    return files


class SpeedCNN(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32)[None, :, None])

        def block(a, b, k, s):
            return nn.Sequential(nn.Conv1d(a, b, k, stride=s, padding=k // 2), nn.BatchNorm1d(b), nn.ReLU())
        self.conv = nn.Sequential(block(4, 32, 9, 2), block(32, 64, 7, 2), block(64, 96, 5, 2), block(96, 128, 5, 2), block(128, 128, 3, 2), block(128, 128, 3, 2))
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, x):
        h = self.conv(x / self.scale)
        o = self.head(torch.cat([h.mean(2), h.amax(2)], 1))
        return o[:, 0], o[:, 1].clamp(-4, 5)


def sample(files, names, weights, batch, rng, augment=True):
    X, Y = np.empty((batch, 4, N), np.float32), np.empty(batch, np.float32)
    picks = rng.choice(len(names), batch, p=weights)
    for i, k in enumerate(picks):
        f = files[names[k]]
        while True:
            sec = int(rng.integers(WINDOW_S, len(f["v"])))
            if np.isfinite(f["v"][sec]):
                break
        X[i] = f["x"][sec * FS - N:sec * FS].T
        Y[i] = f["v"][sec]
    if augment:
        X *= rng.lognormal(0, 0.25, (batch, 4, 1)).astype(np.float32)
        X[:, 2] *= rng.choice([-1.0, 1.0], (batch, 1)).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(Y)


def predict_all(net, f, device, batch=512):
    """Speed for every second of a recording, from the 8 s before it."""
    secs = np.arange(WINDOW_S, len(f["v"]))
    out = np.full(len(f["v"]), np.nan, np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(secs), batch):
            s = secs[i:i + batch]
            x = np.stack([f["x"][t * FS - N:t * FS].T for t in s])
            out[s] = net(torch.from_numpy(x).to(device))[0].cpu().numpy()
    return out


def embeddings(net, f, device, batch=512):
    """The CNN's last hidden layer for every second of a recording, used to fit it to one car."""
    secs = np.arange(WINDOW_S, len(f["v"]))
    out = np.full((len(f["v"]), 64), np.nan, np.float32)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(secs), batch):
            s = secs[i:i + batch]
            x = torch.from_numpy(np.stack([f["x"][t * FS - N:t * FS].T for t in s])).to(device)
            h = net.conv(x / net.scale)
            h = torch.cat([h.mean(2), h.amax(2)], 1)
            out[s] = net.head[1](net.head[0](h)).cpu().numpy()
    return out


def save_embeddings():
    """Embeddings per phone recording, each from the CNN that did not train on that car."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    target = "/Volumes/T7/idr_data/embeddings"
    os.makedirs(target, exist_ok=True)
    for car in ("VW_Golf", "VW_Passat"):
        c = torch.load(config.OUT / f"cnn_without_{car}.pt", weights_only=False)
        net = SpeedCNN(c["scale"]).to(device)
        net.load_state_dict(c["state"])
        for key, f in load([car]).items():
            np.save(f"{target}/{key}.npy", embeddings(net, f, device))
        print("embeddings saved for", car, flush=True)


def train(test_car):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    other = "VW_Passat" if test_car == "VW_Golf" else "VW_Golf"
    files = load([other])
    recordings = sorted({k.rsplit("__", 1)[0] for k in files})
    held = {recordings[i] for i in rng.choice(len(recordings), max(1, len(recordings) // 5), replace=False)}
    names = [k for k in files if k.rsplit("__", 1)[0] not in held]
    check = [k for k in files if k.rsplit("__", 1)[0] in held]
    weights = np.array([np.isfinite(files[k]["v"]).sum() for k in names], float)
    weights /= weights.sum()
    scale = np.median(np.vstack([np.nanstd(files[k]["x"], axis=0) for k in names]), axis=0)
    net = SpeedCNN(scale).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs, steps, batch = 25, 200, 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, wait, t0 = 1e9, 0, time.time()
    print(f"without {test_car}: {len(names)} training files, {len(check)} check files, {sum(p.numel() for p in net.parameters()):,} parameters", flush=True)
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for _ in range(steps):
            x, y = sample(files, names, weights, batch, rng)
            pred, log_var = net(x.to(device))
            y = y.to(device)
            loss = nn.functional.smooth_l1_loss(pred, y) if epoch < 3 else (0.5 * (log_var + (pred - y) ** 2 / log_var.exp())).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        errors = []
        for k in check[::2]:
            p, v = predict_all(net, files[k], device), files[k]["v"]
            ok = np.isfinite(p) & np.isfinite(v)
            errors.append(np.abs(p - v)[ok])
        score = float(np.concatenate(errors).mean())
        print(f"  epoch {epoch + 1:2d} loss {total / steps:6.3f} check MAE {score:5.2f} m/s ({time.time() - t0:.0f} s)", flush=True)
        if score < best:
            best, wait = score, 0
            torch.save({"state": net.state_dict(), "scale": scale, "score": score}, config.OUT / f"cnn_without_{test_car}.pt")
        else:
            wait += 1
            if wait >= 8:
                break
    print(f"without {test_car}: best check MAE {best:.2f} m/s", flush=True)


def anchored(A, v, t, s):
    return np.c_[A[t], A[t] - A[s], np.full(len(t), v[s]), t - s].astype(np.float32)


def compare():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows, mae = [], []
    for test_car in ("VW_Golf", "VW_Passat"):
        c = torch.load(config.OUT / f"cnn_without_{test_car}.pt", weights_only=False)
        net = SpeedCNN(c["scale"]).to(device)
        net.load_state_dict(c["state"])
        trees = pd.read_pickle(config.OUT / f"generic_for_{test_car}.pkl")
        for key, f in load([test_car]).items():
            v = f["v"]
            cnn = predict_all(net, f, device)
            ok = np.isfinite(cnn) & np.isfinite(v) & (v > 1)
            mae.append(dict(phone=key.split("__")[3], env=key.split("__")[1], err=np.abs(cnn - v)[ok].sum(), n=ok.sum()))
            with np.load(config.OUT / "hirate" / f"{key}.npz", allow_pickle=False) as z:
                F, vt = z["F"], z["v"]
            n = min(len(v), len(F))
            last = n - OUT_S - 1
            if last <= 700:
                continue
            good = pd.Series(np.isfinite(v[:n])).rolling(OUT_S + 1).min().shift(-OUT_S).fillna(0).values[:last] > 0
            cand = np.where(good & (v[:last] > 3) & (np.arange(last) >= 600))[0]
            rng = np.random.default_rng(sum(map(ord, key.rsplit("__", 1)[0])))
            for s in rng.choice(cand, min(20, len(cand)), replace=False) if len(cand) else []:
                s = int(s)
                t = np.arange(s + 1, s + OUT_S + 1)
                true = v[t]
                tree = np.clip(v[s] + trees.predict(anchored(F, v, t, s)), 0, None)
                wave = np.clip(v[s] + cnn[t] - cnn[s], 0, None)
                guess = {"hold speed": np.full(OUT_S, v[s]), "trees 10 Hz": tree, "CNN waveform": wave, "average of both": 0.5 * (tree + wave), "CNN absolute": np.clip(cnn[t], 0, None)}
                for method, g in guess.items():
                    for L in LENGTHS:
                        rows.append(dict(method=method, env=key.split("__")[1], L=L, dist=true[:L].sum(), err=abs(g[:L].sum() - true[:L].sum())))
    m = pd.DataFrame(mae)
    print("CNN absolute speed error on the unseen car (moving seconds), by phone, m/s:")
    print((m.groupby("phone").err.sum() / m.groupby("phone").n.sum()).round(2).to_string())
    print("by road:", (m.groupby("env").err.sum() / m.groupby("env").n.sum()).round(2).to_dict(), "overall %.2f" % (m.err.sum() / m.n.sum()))
    r = pd.DataFrame(rows)
    r = r[r.dist > 20]
    r["pct"] = 100 * r.err / r.dist
    r.to_csv(config.OUT / "cnn_compare.csv", index=False)
    pd.set_option("display.width", 170)
    print(r.groupby(["method", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(1).unstack("L").to_string())
    print("\n60 s total error %, by road:")
    q = r[r.L == 60]
    print(q.groupby(["env", "method"], sort=False).apply(lambda x: 100 * x.err.sum() / x.dist.sum(), include_groups=False).round(1).unstack("method").to_string())


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2])
    elif sys.argv[1] == "embed":
        save_embeddings()
    else:
        compare()
