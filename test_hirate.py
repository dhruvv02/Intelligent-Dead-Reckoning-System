"""The decisive test: does vibration above 5 Hz improve outage distance on a car or phone the model never trained on?

Same model every time (anchored boosted trees, as in v10). Only the input changes:
    10 Hz      the v10 system's 89 features, from sensors averaged to 10 Hz
    + 20 Hz    adds vibration bands up to 20 Hz and the peak vibration frequency
    + 50 Hz    adds bands up to 50 Hz (the limit of a 100 Hz phone)
    + 199 Hz   adds bands up to 199 Hz (Android phones only)

Two tests, always on data not used for training:
    new car    train on one car, test on the other
    new phone  train on other phones and other recordings of both cars

usage: python3 -I test_hirate.py out/hirate
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ANCHOR_MAX_S = 120
LENGTHS = (30, 60, 120)
OUTAGES_PER_FILE = 20
BANDS = ("5-10", "10-20", "20-35", "35-50", "50-80", "80-120", "120-160", "160-199")
SIGNALS = ("vert", "horiz", "rot")


def load(folder):
    files = []
    for path in sorted(glob.glob(f"{folder}/*.npz")):
        car, env, rec, phone = os.path.basename(path)[:-4].split("__")
        with np.load(path, allow_pickle=False) as z:
            F, B, v = z["F"], z["B"], z["v"]
        band_names = [f"{s}_{b}" for s in SIGNALS for b in BANDS + ("peak", "centre")]
        extra = pd.DataFrame(B, columns=band_names)
        slow = extra.rolling(5, min_periods=1).mean().add_suffix("_5s")
        slower = extra.rolling(15, min_periods=1).mean().add_suffix("_15s")
        files.append(dict(car=car, env=env, rec=f"{car}/{env}/{rec}", phone=phone, F=F, extra=pd.concat([extra, slow, slower], axis=1), v=v, android=not phone.startswith("iPhone")))
    return files


def columns_for(all_columns, top_band):
    """Vibration columns up to this band. top_band = 0 means none."""
    if top_band == 0:
        return []
    allowed = BANDS[:top_band]
    return [c for c in all_columns if any(f"_{b}" in c for b in allowed) or "peak" in c or "centre" in c]


def inputs(f, cols):
    return np.c_[f["F"], f["extra"][cols].values] if cols else f["F"]


def pairs(files, cols, rng):
    """Training rows: a moment and an earlier anchor in the same drive, up to 120 s back."""
    X, y = [], []
    for f in files:
        A, v = inputs(f, cols), f["v"]
        t = np.arange(ANCHOR_MAX_S + 10, len(v))
        a = t - rng.integers(1, ANCHOR_MAX_S + 1, len(t))
        ok = np.isfinite(v[t]) & np.isfinite(v[a])
        t, a = t[ok], a[ok]
        X.append(np.c_[A[t], A[t] - A[a], v[a], t - a].astype(np.float32))
        y.append(v[t] - v[a])
    return np.vstack(X), np.concatenate(y)


def outages(f, rng):
    v = f["v"]
    last = len(v) - ANCHOR_MAX_S - 1
    if last <= 0:
        return []
    window_ok = pd.Series(np.isfinite(v)).rolling(ANCHOR_MAX_S + 1).min().shift(-ANCHOR_MAX_S).fillna(0).values[:last] > 0
    cand = np.where(window_ok & (v[:last] > 3))[0]
    return rng.choice(cand, min(OUTAGES_PER_FILE, len(cand)), replace=False) if len(cand) else []


def evaluate(model, files, cols, label, test, seed=5):
    rows, rng = [], np.random.default_rng(seed)
    for f in files:
        A, v = inputs(f, cols), f["v"]
        for s in outages(f, rng):
            s = int(s)
            t = np.arange(s + 1, s + ANCHOR_MAX_S + 1)
            X = np.c_[A[t], A[t] - A[s], np.full(len(t), v[s]), t - s].astype(np.float32)
            guess = {label: np.clip(v[s] + model.predict(X), 0, None), "hold speed": np.full(len(t), v[s])}
            for method, g in guess.items():
                for L in LENGTHS:
                    rows.append(dict(test=test, method=method, env=f["env"], phone=f["phone"], rec=f["rec"], L=L, dist=v[t[:L]].sum(), err=abs(g[:L].sum() - v[t[:L]].sum())))
    return rows


def fit(train, cols, seed=0):
    X, y = pairs(train, cols, np.random.default_rng(seed))
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed).fit(X, y)


def table(rows):
    r = pd.DataFrame(rows)
    r = r[r.dist > 20]
    r["pct"] = 100 * r.err / r.dist
    return r, r.groupby(["test", "method", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), n=len(q))), include_groups=False).round(1).unstack("L")


def main():
    files = load(sys.argv[1])
    print(len(files), "phone recordings;", round(sum(len(f["v"]) for f in files) / 3600, 1), "phone-hours;", sorted({f["rec"] for f in files}).__len__(), "recordings", flush=True)
    every = list(files[0]["extra"].columns)
    sets = [("10 Hz", 0), ("+ 20 Hz", 2), ("+ 50 Hz", 4)]
    rows = []
    for label, top in sets:                                # new car, all six phones
        cols = columns_for(every, top)
        for test_car in ("VW_Golf", "VW_Passat"):
            model = fit([f for f in files if f["car"] != test_car], cols)
            rows += evaluate(model, [f for f in files if f["car"] == test_car], cols, label, "new car, all phones")
        print("new car done:", label, flush=True)
    recordings = sorted({f["rec"] for f in files})
    folds = [set(recordings[k::2]) for k in range(2)]
    for label, top in sets:                                # new phone and new recording
        cols = columns_for(every, top)
        for phone in sorted({f["phone"] for f in files}):
            for held in folds:
                model = fit([f for f in files if f["phone"] != phone and f["rec"] not in held], cols)
                rows += evaluate(model, [f for f in files if f["phone"] == phone and f["rec"] in held], cols, label, "new phone and drive")
        print("new phone done:", label, flush=True)
    android = [f for f in files if f["android"]]
    for label, top in [("10 Hz", 0), ("+ 50 Hz", 4), ("+ 199 Hz", 8)]:     # how far up is useful? Android only
        cols = columns_for(every, top)
        for test_car in ("VW_Golf", "VW_Passat"):
            model = fit([f for f in android if f["car"] != test_car], cols)
            rows += evaluate(model, [f for f in android if f["car"] == test_car], cols, label, "new car, Android only")
        print("android done:", label, flush=True)
    r, t = table(rows)
    r.to_csv(os.path.join(os.path.dirname(sys.argv[1].rstrip("/")), "hirate_results.csv"), index=False)
    pd.set_option("display.width", 170)
    print(t.drop(columns="n", level=0).to_string())
    print("\nnew car, all phones, 60 s, by road type: total error %")
    q = r[(r.test == "new car, all phones") & (r.L == 60)]
    print(q.groupby(["env", "method"], sort=False).apply(lambda x: 100 * x.err.sum() / x.dist.sum(), include_groups=False).round(1).unstack("method").to_string())


if __name__ == "__main__":
    main()
