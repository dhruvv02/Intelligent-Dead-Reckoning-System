"""Does the waveform CNN become useful when fitted to this car's own last 10 minutes?
The CNN stays frozen. Only a ridge regression from its last hidden layer to speed is refitted before each outage.
Compared with the trees and with the small own-car tree model, on the car the CNN and trees did not train on.
RTK speed + 0.3 m/s noise stands in for phone GPS speed here. usage: python3 test_cnn_own_car.py"""
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor as H

import config
from speed_cnn import OUT_S, SpeedCNN, embeddings, load

HISTORY_S = 600
PHONES = ("iPhone_8_Plus", "Galaxy_S10", "Galaxy_Z_Fold5", "Mi_11")
LENGTHS = (30, 60, 120)
BANDS = 8


def ridge_change(E, label, past, future, start, lam=30.0):
    mean, sd = E[past].mean(0), E[past].std(0) + 1e-3
    X = (E[past] - mean) / sd
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ (label - label.mean()))
    return ((E[future] - mean) / sd - (E[[start]] - mean) / sd) @ w


rows = []
device = "mps" if torch.backends.mps.is_available() else "cpu"
for car in ("VW_Golf", "VW_Passat"):
    c = torch.load(config.OUT / f"cnn_without_{car}.pt", weights_only=False)
    net = SpeedCNN(c["scale"]).to(device)
    net.load_state_dict(c["state"])
    trees = pd.read_pickle(config.OUT / f"generic_for_{car}.pkl")
    for key, f in load([car]).items():
        if key.split("__")[3] not in PHONES:
            continue
        v = f["v"]
        E = embeddings(net, f, device)
        with np.load(config.OUT / "hirate" / f"{key}.npz", allow_pickle=False) as z:
            F, B = z["F"], z["B"]
        B = B[:, ~np.isnan(B).all(0)]
        high = np.c_[F, pd.DataFrame(B).rolling(5, min_periods=1).mean().values]
        n = min(len(v), len(F))
        last = n - OUT_S - 1
        if last <= HISTORY_S + 100:
            continue
        good = pd.Series(np.isfinite(v[:n])).rolling(OUT_S + 1).min().shift(-OUT_S).fillna(0).values[:last] > 0
        cand = np.where(good & (v[:last] > 3) & (np.arange(last) >= HISTORY_S))[0]
        rng = np.random.default_rng(sum(map(ord, key.rsplit("__", 1)[0])))
        for s in rng.choice(cand, min(20, len(cand)), replace=False) if len(cand) else []:
            s = int(s)
            t = np.arange(s + 1, s + OUT_S + 1)
            past = np.arange(s - HISTORY_S, s + 1)
            past = past[np.isfinite(v[past]) & np.isfinite(E[past]).all(1)]
            if len(past) < 300:
                continue
            label = v[past] + rng.normal(0, 0.3, len(past))
            true = v[t]
            tree = np.clip(v[s] + trees.predict(np.c_[F[t], F[t] - F[s], np.full(OUT_S, v[s]), t - s].astype(np.float32)), 0, None)
            cnn_own = np.clip(v[s] + ridge_change(E, label, past, t, s), 0, None)
            m = H(max_iter=60, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=1.0, random_state=0).fit(high[past], label)
            tree_own = np.clip(v[s] + m.predict(high[t]) - m.predict(high[[s]])[0], 0, None)
            guess = {"hold speed": np.full(OUT_S, v[s]), "trees": tree, "own-car small trees": tree_own, "own-car CNN": cnn_own, "trees + own trees": 0.5 * (tree + tree_own), "trees + own CNN": 0.5 * (tree + cnn_own), "trees + own trees + own CNN": (tree + tree_own + cnn_own) / 3}
            for method, g in guess.items():
                for L in LENGTHS:
                    rows.append(dict(method=method, env=key.split("__")[1], L=L, dist=true[:L].sum(), err=abs(g[:L].sum() - true[:L].sum())))
    print("done", car, flush=True)
r = pd.DataFrame(rows)
r = r[r.dist > 20]
r["pct"] = 100 * r.err / r.dist
r.to_csv(config.OUT / "cnn_own_car.csv", index=False)
pd.set_option("display.width", 170)
print(r.groupby(["method", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(1).unstack("L").to_string())
print("\n60 s total error %, by road:")
q = r[r.L == 60]
print(q.groupby(["env", "method"], sort=False).apply(lambda x: 100 * x.err.sum() / x.dist.sum(), include_groups=False).round(1).unstack("method").to_string())
print("outages per method", len(q) // q.method.nunique())
