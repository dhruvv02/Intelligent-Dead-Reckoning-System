"""Experiment 4, sample only. A forward tracker over speed: starts from the known speed, then each second combines how speed can change,
the trees' estimate, and the wheel-rotation comb. Compared with the trees alone on the same outages, on distance error.
Calibration uses only GPS speed before the outage. The comb is used only if calibration is clear (z >= Z_MIN)."""
import pickle
import sys

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import tyre

import idr_all_in_one_new as legacy

Z_MIN = 3.0
GRID = tyre.SPEEDS
OUT = common.os.path.join(common.HERE, "out")


def track(S, f, row_of, v0, tree, ratio, beta, sigma_tree, sigma_step=1.0, gate=0.0):
    """Handover: while the speed is below the gate the trees are used as they are, and the tracker restarts from them."""
    p = np.exp(-0.5 * ((GRID - v0) / 0.5) ** 2)
    kernel = np.exp(-0.5 * (np.arange(-40, 41) * 0.1 / sigma_step) ** 2)
    out = np.zeros(len(tree))
    for i, t in enumerate(tree):
        if GRID @ (p / p.sum()) < gate and t < gate:
            out[i] = t
            p = np.exp(-0.5 * ((GRID - t) / 1.0) ** 2)
            continue
        p = np.convolve(p, kernel, "same")
        like = np.exp(-0.5 * ((GRID - t) / sigma_tree) ** 2) if sigma_tree else np.ones(len(GRID))
        r = row_of(i)
        if ratio is not None and beta and 0 <= r < len(S):
            like = like * np.exp(beta * np.clip(tyre.comb(S[r], f, ratio), -3, 3))
        p = p * like
        p /= p.sum()
        out[i] = GRID @ p
    return out


def run(name, vert, v, F, model, n_out=12, seed=0):
    n = min(len(v), len(vert) // tyre.FS, len(F))
    S, f = tyre.flat_spectrogram(vert, n, 4)
    speed_mid = v[2:n - 2][:len(S)]
    rng = np.random.default_rng(seed)
    good = pd.Series(np.isfinite(v[:n])).rolling(122).min().shift(-121).fillna(0).values > 0
    cand = np.where(good & (v[:n] > 3) & (np.arange(n) >= 180) & (np.arange(n) < n - 125))[0]
    rows = []
    for s in (rng.choice(cand, min(n_out, len(cand)), replace=False) if len(cand) else []):
        s = int(s)
        past = np.arange(max(s - 600 - 4, 0), s - 4)
        ratio, z, _ = tyre.calibrate(S, f, speed_mid, past)
        use = ratio if z >= Z_MIN else None
        tree = model.predict_anchored(F, s, float(v[s]), 120)[0]
        true = v[s + 1:s + 121]
        row_of = lambda i: s + 1 + i - 4
        guesses = {"trees": tree, "hold": np.full(120, v[s])}
        for gate in (12.0, 15.0, 18.0, 21.0):
            for beta, sig in ((3.0, 4.0),):
                guesses[f"handover {gate:.0f}"] = track(S, f, row_of, v[s], tree, use, beta, sig, gate=gate) if use is not None else tree
        for k, g in guesses.items():
            for L in (30, 60, 120):
                rows.append(dict(name=name, method=k, s=s, L=L, v0=v[s], dist=true[:L].sum(), signed=g[:L].sum() - true[:L].sum(), z=z, ratio=ratio or 0))
    return rows


def hirate_F(key):
    with np.load(f"{common.os.path.dirname(common.HERE)}/out/hirate/{key}.npz", allow_pickle=False) as z:
        return z["F"]


load = lambda n: pickle.load(open(f"{common.os.path.dirname(common.HERE)}/out/{n}.pkl", "rb"))
wg, wp, c1 = load("trees_final_without_VW_Golf"), load("trees_final_without_VW_Passat"), load("trees_comma_car1")
R = []
for car, model in (("VW_Golf", wg), ("VW_Passat", wp)):
    for env, rec in (("Highway", "recording_1"), ("Expressway", "recording_1"), ("Urban_Road", "recording_1"), ("Urban_Road", "recording_2")):
        for phone in ("iPhone_8_Plus", "Mi_11"):
            key = f"{car}__{env}__{rec}__{phone}"
            vert, v = common.sixphone_raw(car, env, rec, phone)
            R += run(key, vert, v, hirate_F(key), model)
            print("done", key, flush=True)
for chunk, date in ((3, "2018-05-13--12-07-39"), (3, "2018-05-01--10-47-27"), (4, "2018-05-2"), ):
    try:
        vert, v = common.comma_raw(chunk, date)
    except Exception as e:
        print("skip", date, e)
        continue
    d = [p for p in __import__("glob").glob(f"{common.T7}/comma_drives_c{chunk}/*{date}*.pkl")]
    if not d:
        continue
    F = legacy.ai_features(pd.read_pickle(d[0])[["ax", "ay", "az", "gx", "gy", "gz"]]).values
    R += run("comma " + date, vert, v, F, c1)
    print("done", date, flush=True)
r = pd.DataFrame(R)
r = r[r.dist > 20]
r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
r.to_csv(f"{OUT}/exp6.csv", index=False)
pd.set_option("display.width", 170)
t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), ratio=1 + q.signed.sum() / q.dist.sum()))
print(r.groupby(["method", "L"], sort=False).apply(t, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
r["band"] = pd.cut(r.v0, [0, 10, 15, 20, 25, 45])
print("\n60 s total % by start speed:")
print(r[r.L == 60].groupby(["method", "band"], observed=True, sort=False).apply(lambda q: 100 * q.err.sum() / q.dist.sum(), include_groups=False).round(2).unstack("band").to_string())
