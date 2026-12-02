"""Does learning from this car's own last minutes of GPS speed help, and does high-rate vibration help then?

Before each outage a small model is fitted on the last 10 minutes of this drive only, using features and speed.
Its speed change since the outage began is added to the last known speed. Only past data is used.
A generic model trained on the other car is included for comparison, alone and averaged with the own-car model.
GPS speed noise is imitated by adding 0.3 m/s to the training speed.

usage: python3 -I test_per_car.py out/hirate
"""
import glob
import os
import sys
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as H

HISTORY_S, OUT_S, PER_FILE = 600, 120, 20
LENGTHS = (30, 60, 120)
BANDS = ("5-10", "10-20", "20-35", "35-50", "50-80", "80-120", "120-160", "160-199")
SIGNALS = ("vert", "horiz", "rot")


def read(path):
    car, env, rec, phone = os.path.basename(path)[:-4].split("__")
    with np.load(path, allow_pickle=False) as z:
        F, B, v = z["F"], z["B"], z["v"]
    extra = pd.DataFrame(B, columns=[f"{s}_{b}" for s in SIGNALS for b in BANDS + ("peak", "centre")])
    keep = [c for c in extra if not extra[c].isna().all()]        # a 100 Hz phone has no bands above 50 Hz
    extra = extra[keep]
    high = np.c_[extra.values, extra.rolling(5, min_periods=1).mean().values]
    # for the 10 Hz model, the slower-moving summaries of the v10 features
    return dict(car=car, env=env, rec=rec, phone=phone, F=F, high=np.c_[F, high], v=v)


def anchored(A, v, t, a):
    return np.c_[A[t], A[t] - A[a], v[a], t - a].astype(np.float32)


def fit_generic(files, seed=0):
    rng, X, y = np.random.default_rng(seed), [], []
    for path in files:
        f = read(path)
        A, v = f["F"], f["v"]
        t = np.arange(130, len(v))
        a = t - rng.integers(1, 121, len(t))
        ok = np.isfinite(v[t]) & np.isfinite(v[a])
        X.append(anchored(A, v, t[ok], a[ok]))
        y.append(v[t[ok]] - v[a[ok]])
    return H(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed).fit(np.vstack(X), np.concatenate(y))


def own(A, v, s, rng):
    """Fitted on this drive's last 10 minutes only. Predicts speed; we use its change since the start of the outage."""
    past = np.arange(max(s - HISTORY_S, 0), s + 1)
    past = past[np.isfinite(v[past])]
    if len(past) < 300:
        return None
    label = v[past] + rng.normal(0, 0.3, len(past))
    model = H(max_iter=60, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=1.0, random_state=0).fit(A[past], label)
    t = np.arange(s + 1, s + OUT_S + 1)
    return v[s] + model.predict(A[t]) - model.predict(A[[s]])[0], past


def job(a):
    path, generic_path = a
    f = read(path)
    generic = pd.read_pickle(generic_path)
    v, rows = f["v"], []
    rng = np.random.default_rng(abs(hash(f["rec"] + f["env"])) % 1000)
    last = len(v) - OUT_S - 1
    if last <= HISTORY_S:
        return rows
    good = pd.Series(np.isfinite(v)).rolling(OUT_S + 1).min().shift(-OUT_S).fillna(0).values[:last] > 0
    cand = np.where(good & (v[:last] > 3) & (np.arange(last) >= HISTORY_S))[0]
    for s in (rng.choice(cand, min(PER_FILE, len(cand)), replace=False) if len(cand) else []):
        s = int(s)
        t = np.arange(s + 1, s + OUT_S + 1)
        gen = np.clip(v[s] + generic.predict(anchored(f["F"], v, t, np.full(OUT_S, s))), 0, None)
        low, high = own(f["F"], v, s, rng), own(f["high"], v, s, rng)
        if low is None or high is None:
            continue
        seen = v[low[1]]
        guess = {"hold speed": np.full(OUT_S, v[s]), "generic 10 Hz": gen, "own car 10 Hz": np.clip(low[0], 0, None), "own car high-rate": np.clip(high[0], 0, None),
                 "generic + own 10 Hz": 0.5 * (gen + np.clip(low[0], 0, None)), "generic + own high-rate": 0.5 * (gen + np.clip(high[0], 0, None))}
        inside = np.mean((v[t] >= seen.min() - 1) & (v[t] <= seen.max() + 1))
        for method, g in guess.items():
            for L in LENGTHS:
                rows.append(dict(method=method, env=f["env"], phone=f["phone"], L=L, dist=v[t[:L]].sum(), err=abs(g[:L].sum() - v[t[:L]].sum()), covered=inside))
    return rows


def main():
    folder = sys.argv[1]
    paths = sorted(glob.glob(f"{folder}/*.npz"))
    out = os.path.dirname(folder.rstrip("/"))
    generic = {}
    for car in ("VW_Golf", "VW_Passat"):
        generic[car] = f"{out}/generic_for_{car}.pkl"
        pd.to_pickle(fit_generic([p for p in paths if car not in os.path.basename(p)]), generic[car])
        print("generic model ready for", car, flush=True)
    jobs = [(p, generic["VW_Golf" if "VW_Golf" in os.path.basename(p) else "VW_Passat"]) for p in paths]
    with ProcessPoolExecutor(9) as pool:
        rows = sum(pool.map(job, jobs), [])
    r = pd.DataFrame(rows)
    r = r[r.dist > 20]
    r["pct"] = 100 * r.err / r.dist
    r.to_csv(f"{out}/per_car_results.csv", index=False)
    pd.set_option("display.width", 170)
    print(r.groupby(["method", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(1).unstack("L").to_string())
    q = r[r.L == 60]
    print("\n60 s total error %, by road type:")
    print(q.groupby(["env", "method"], sort=False).apply(lambda x: 100 * x.err.sum() / x.dist.sum(), include_groups=False).round(1).unstack("method").to_string())
    print("\n60 s total error %, by phone type:")
    q = q.assign(kind=np.where(q.phone.str.startswith("iPhone"), "iPhone 100 Hz", "Android 400 Hz"))
    print(q.groupby(["kind", "method"], sort=False).apply(lambda x: 100 * x.err.sum() / x.dist.sum(), include_groups=False).round(1).unstack("method").to_string())
    print("\noutages per method", len(q) // q.method.nunique(), "| share of outage speeds inside the speeds seen in the last 10 min: median %.0f%%" % (100 * q.covered.median()))


if __name__ == "__main__":
    main()
