"""exp57, speed alone: Multi-Anchor Consensus, a new speed algorithm for vehicles the model never saw.

Today the anchored trees predict speed from ONE reference: the last GPS speed before the outage. Multi-Anchor Consensus uses MANY: every few
seconds of the last ~9 minutes of this drive's own GPS (phone GPS, past only) is an anchor a_i with a known speed. For each second t of the
outage, each anchor predicts  v_i(t) = v_gps(a_i) + model(F[t], F[t] - F[a_i], v_gps(a_i), t - a_i),  and the estimates are combined with
weights that favour anchors whose sensor features look most like now (small feature change -> small, reliable predicted change). In effect
the drive's own recent GPS calibrates the vibration-to-speed mapping for this vehicle and phone, with no retraining.

Fair test of generalisation: trees trained on IO-VNBD training drives ONLY; tested on comma chunks 3-4 and the six-phone sample (vehicles,
phones and countries never seen) and on IO-VNBD validation. Distance error over 30/60/120 s from the outage start.
usage: python3 lab/exp57_multianchor.py"""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import common
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
import idr_all_in_one_new as I

HZ = 10
LONG_MAX = 660                 # the long model is trained for up to this many seconds since the anchor
HISTORY = 540                  # anchors come from this many seconds before the outage
STEP = 5                       # one anchor every STEP seconds
N_WIN = 25                     # windows per drive per length


def table(item):
    name, d = item
    f = I.ai_features(d)
    v = d["true_speed"].values[::HZ].astype(float)
    g = (d["gps_speed"].values[::HZ] if "gps_speed" in d else v).astype(float)
    n = min(len(f), len(v), len(g))
    return name, f.iloc[:n].values.astype(np.float32), v[:n], g[:n]


def pairs(rows, max_s, rng, per=2):
    Xs, ys = [], []
    for name, F, v, g in rows:
        if len(F) < max_s + 20:
            continue
        t = np.repeat(np.arange(max_s + 10, len(F)), per)
        # horizons spread over 1..max_s, with more short ones (log-uniform), so short horizons stay well learned
        h = np.clip(np.exp(rng.uniform(0, np.log(max_s), len(t))).astype(int), 1, max_s)
        a = t - h
        Xs.append(np.c_[F[t], F[t] - F[a], v[a], t - a]); ys.append(v[t] - v[a])
    X_, y_ = np.vstack(Xs), np.concatenate(ys)
    X_[np.isinf(X_)] = np.nan
    return X_, y_


def run_set(args):
    rows, label, models, sd, seed = args
    rng = np.random.default_rng(seed)
    out = []
    for name, F, v, g in rows:
        Fz = np.nan_to_num(F / sd)
        for L in (30, 60, 120):
            st = np.flatnonzero((v[:len(v) - L - 1] > 3))
            st = st[st >= HISTORY + 10]
            for s in rng.choice(st, min(N_WIN, len(st)), replace=False) if len(st) else []:
                t = s + 1 + np.arange(L)
                truth = v[t].sum()
                est = {}
                # baselines: one anchor at the outage start (the frozen approach), short and long models
                for key in ("standard", "long"):
                    Z = np.c_[F[t], F[t] - F[s], np.full(L, g[s]), t - s]
                    est[f"single anchor ({key} model)"] = np.clip(g[s] + models[key].predict(Z), 0, None)
                # Multi-Anchor Consensus
                anchors = np.arange(s, s - HISTORY - 1, -STEP)
                anchors = anchors[(anchors >= 0) & np.isfinite(g[anchors])]
                A, T = np.meshgrid(anchors, t, indexing="ij")              # anchors x seconds
                Z = np.c_[F[T.ravel()], F[T.ravel()] - F[A.ravel()], g[A.ravel()], (T - A).ravel()]
                Z[np.isinf(Z)] = np.nan
                P = (g[A.ravel()] + models["long"].predict(Z)).reshape(A.shape)
                D = ((Fz[T.ravel()] - Fz[A.ravel()]) ** 2).mean(1).reshape(A.shape)   # feature change since each anchor
                Dn = D / (np.median(D, axis=0, keepdims=True) + 1e-9)
                # analog matching: the GPS speed of the anchors whose features look most like now, no model in between
                Ga = g[A]
                single = est["single anchor (standard model)"]
                est["hold last GPS speed"] = np.full(L, g[s])
                est["mean GPS speed, last 9 min"] = np.full(L, np.nanmean(g[anchors]))
                for tau in (0.05, 0.1):
                    W = np.exp(-(Dn - Dn.min(0, keepdims=True)) / tau)
                    W = W / W.sum(0, keepdims=True)
                    an = (W * Ga).sum(0)
                    spread = np.sqrt((W * (Ga - an) ** 2).sum(0))                  # do the matched moments agree on speed?
                    est[f"analog, tau {tau}"] = an
                    est[f"single + 0.3 analog tau {tau}"] = 0.7 * single + 0.3 * an
                    for s0 in (1.0, 2.0, 4.0):                                    # gate: trust analog only when the matches agree
                        w = 0.6 * np.exp(-spread / s0)
                        est[f"gated analog tau {tau}, s0 {s0}"] = (1 - w) * single + w * an
                for arm, p in est.items():
                    out.append(dict(set=label, L=L, arm=arm, err=abs(p.sum() - truth), dist=truth, hard=abs(v[t[-1]] - v[s]) > 5))
    return out


if __name__ == "__main__":
    io = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
    train = {k: d for k, d in io.items() if k not in I.VALIDATION_DRIVES}
    val = {k: d for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    comma = {os.path.basename(p)[:-4]: pd.read_pickle(p) for k in (3, 4) for p in sorted(glob.glob(f"{config.T7}/comma_drives_c{k}/[!.]*.pkl"))}
    comma = {f"{k}__{s}": g.reset_index(drop=True) for k, d in comma.items() for s, g in d.groupby("session") if len(g) > 7000}
    six = {os.path.basename(p)[:-4]: pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(common.HERE, "out", "nav_sample", "[!.]*.pkl")))}
    with ProcessPoolExecutor(8) as pool:
        R_train = list(pool.map(table, train.items()))
        R_val, R_comma, R_six = list(pool.map(table, val.items())), list(pool.map(table, comma.items())), list(pool.map(table, six.items()))
    print("drives: train", len(R_train), "val", len(R_val), "comma pieces", len(R_comma), "six", len(R_six), flush=True)
    models = {}
    for key, mx in (("standard", I.ANCHOR_MAX_S), ("long", LONG_MAX)):
        A, y = pairs(R_train, mx, np.random.default_rng(0))
        models[key] = HGB(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4).fit(A, y)
        print(key, "model trained on", len(y), "pairs", flush=True)
    sd = np.nanstd(np.vstack([F for _, F, _, _ in R_train]), 0) + 1e-6
    jobs = [(R_val, "IO-VNBD validation", models, sd, 1), (R_comma, "comma c3-c4 (unseen car)", models, sd, 2), (R_six, "six-phone sample (unseen cars)", models, sd, 3)]
    with ProcessPoolExecutor(3) as pool:
        D = pd.DataFrame(sum(pool.map(run_set, jobs), []))
    D.to_csv(common.HERE + "/out/exp57c_analog_gated.csv", index=False)
    f = lambda q: 100 * q.err.sum() / q.dist.sum()
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(pd.concat({"all": D.groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L"), "hard": D[D.hard].groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L")}, axis=1).round(2).to_string())
