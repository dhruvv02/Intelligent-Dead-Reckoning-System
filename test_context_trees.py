"""Does telling the speed trees how the car drove before the outage help? Speed only, no navigation.

Same boosted trees with and without a summary of GPS speed over the last two minutes before the anchor (mean, range, spread,
share stopped, trend). Only GPS from before the outage is used, so a navigation system really has it.
Trained on IO-VNBD training drives, one six-phone car and comma car 1. Tested on what training never saw: the other six-phone car,
comma car 2, and IO-VNBD validation drives. The IO-VNBD and six-phone results are the fair ones for a change of country.

usage: python3 test_context_trees.py     (chunks 3 and 4 only: later chunks stay unopened)
"""
import glob
import os
import pickle
import sys
os.environ.setdefault("OMP_NUM_THREADS", "8")

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import config
from context_speed import history
import idr_all_in_one_new as legacy

T7 = "/Volumes/T7/idr_data"
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
ANCHOR_MAX_S = 120
LENGTHS = (30, 60, 120)
OUTAGES = 15
TRAIN_PHONES = ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11")
BINS = [0, 8, 15, 25, 60]


def piece(d, group, name):
    v = d["true_speed"].values[::legacy.HZ].astype(float)
    if "truth_ok" in d:
        v[~d["truth_ok"].values[::legacy.HZ]] = np.nan
    F = legacy.ai_features(d[IMU])
    n = min(len(F), len(v))
    gps = d["gps_speed"].values[::legacy.HZ][:n].astype(float)
    return dict(F=np.asarray(F[:n], np.float32), v=v[:n], H=history(gps), group=group, name=name)


def load():
    out = []
    io = pd.read_pickle(config.DRIVES_FILE)
    for k, d in io.items():
        if k not in legacy.STATIONARY_DRIVES:
            out.append(piece(d, "IO val" if k in legacy.VALIDATION_DRIVES else "IO train", k))
    for p in sorted(glob.glob(f"{T7}/drives10hz/[!.]*.pkl")):
        key = os.path.basename(p)[:-4]
        out.append(piece(pd.read_pickle(p), key.split("__")[0], key))
    for folder, group in (("comma_drives", "comma car 1"), ("comma_drives_c2", "comma car 1"), ("comma_drives_c3", "comma car 2"), ("comma_drives_c4", "comma car 2")):
        for p in sorted(glob.glob(f"{T7}/{folder}/[!.]*.pkl")):
            whole = pd.read_pickle(p)
            for session, part in whole.groupby("session"):
                if len(part) >= 2000:
                    out.append(piece(part.reset_index(drop=True), group, f"{os.path.basename(p)[:-4]}__{session}"))
    return out


def rows(p, t, a, use_context):
    base = [p["F"][t], p["F"][t] - p["F"][a], p["v"][a][:, None], (t - a)[:, None]]
    if use_context:
        base.append(p["H"][a])
    return np.hstack(base).astype(np.float32)


class Averaged:
    """The mean of several tree models trained on different pairs."""

    def __init__(self, members):
        self.members = members

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


def fit(train, use_context, seed=0, pairs=1, iters=300, rate=0.08):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for p in train:
        t = np.repeat(np.arange(ANCHOR_MAX_S + 10, len(p["v"])), pairs)
        if not len(t):
            continue
        a = t - rng.integers(1, ANCHOR_MAX_S + 1, len(t))
        ok = np.isfinite(p["v"][t]) & np.isfinite(p["v"][a])
        t, a = t[ok], a[ok]
        X.append(rows(p, t, a, use_context))
        y.append(p["v"][t] - p["v"][a])
    return HistGradientBoostingRegressor(max_iter=iters, learning_rate=rate, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed).fit(np.vstack(X), np.concatenate(y))


def evaluate(models, tests, seed=5):
    out, rng = [], np.random.default_rng(seed)
    for p in tests:
        v = p["v"]
        last = len(v) - ANCHOR_MAX_S - 1
        if last <= ANCHOR_MAX_S:
            continue
        good = pd.Series(np.isfinite(v)).rolling(ANCHOR_MAX_S + 1).min().shift(-ANCHOR_MAX_S).fillna(0).values[:last] > 0
        cand = np.where(good & (v[:last] > 3) & (np.arange(last) >= ANCHOR_MAX_S))[0]
        for s in (rng.choice(cand, min(OUTAGES, len(cand)), replace=False) if len(cand) else []):
            s = int(s)
            t = np.arange(s + 1, s + ANCHOR_MAX_S + 1)
            a = np.full(len(t), s)
            guess = {"hold": np.full(len(t), v[s])}
            for label, (m, c) in models.items():
                guess[label] = np.clip(v[s] + m.predict(rows(p, t, a, c)), 0, None)
            for label, g in guess.items():
                for L in LENGTHS:
                    out.append(dict(group=p["group"], name=p["name"], s=s, method=label, L=L, v0=v[s], dist=v[t[:L]].sum(), err=abs(g[:L].sum() - v[t[:L]].sum()), signed=g[:L].sum() - v[t[:L]].sum()))
    return out


def main():
    data = load()
    print(len(data), "pieces", pd.Series([p["group"] for p in data]).value_counts().to_dict(), flush=True)
    results = []
    for car in ("VW_Golf", "VW_Passat"):
        other = "VW_Passat" if car == "VW_Golf" else "VW_Golf"
        train = [p for p in data if p["group"] in ("IO train", "comma car 1") or (p["group"] == other and p["name"].split("__")[3] in TRAIN_PHONES)]
        models = {"trees": (fit(train, False), False), "trees + context": (fit(train, True), True),
                  "context, 3x pairs": (fit(train, True, pairs=3), True),
                  "context, 3x pairs, slow boosting": (fit(train, True, pairs=3, iters=600, rate=0.04), True),
                  "context, 3x pairs, 3 models": (Averaged([fit(train, True, seed=k, pairs=3) for k in range(3)]), True)}
        print("trained without", car, flush=True)
        tests = [p for p in data if p["group"] == car]
        if car == "VW_Golf":
            tests += [p for p in data if p["group"] in ("IO val", "comma car 2")]
        results += evaluate(models, tests)
    r = pd.DataFrame(results)
    r = r[r.dist > 20]
    r["pct"] = 100 * r.err / r.dist
    r.to_csv(config.OUT / "context_trees.csv", index=False)
    pd.set_option("display.width", 170)
    f = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), ratio=1 + q.signed.sum() / q.dist.sum()))
    print(r.groupby(["group", "method", "L"], sort=False).apply(f, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
    r["start"] = pd.cut(r.v0, BINS)
    print("\n60 s by start speed (m/s), all test groups:")
    print(r[r.L == 60].groupby(["start", "method"], observed=True, sort=False).apply(f, include_groups=False).round(2).sort_index().to_string())


if __name__ == "__main__":
    main()
