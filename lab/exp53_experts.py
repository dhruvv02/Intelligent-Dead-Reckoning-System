"""exp53, speed alone: dataset experts (after MosaicIMU's carrier experts). One anchored model per training dataset (IO-VNBD training drives;
six-phone), compared with one model on both pooled. Tested on comma chunks 3-4, a car and country neither expert saw, and on IO-VNBD
validation (in-domain for the IO expert). Arms: pooled, IO expert, six expert, average of experts, and experts weighted by how close the
test drive's feature distribution is to each expert's training data (a simple router). usage: python3 lab/exp53_experts.py"""
import glob
import os

import common
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
import idr_all_in_one_new as I
import exp40_forward as X

make = lambda: HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4)


def stats(rows):
    F = np.vstack([f.values for _, f, _, _ in rows]).astype(float)
    return np.nanmean(F, 0), np.nanstd(F, 0) + 1e-6


def evaluate(models, centres, rows, label, rng):
    out = []
    for name, f, e, v in rows:
        F = f.values.astype(np.float32)
        mu = np.nanmean(F, 0)
        dist = {k: float(np.nanmean(((mu - c[0]) / c[1]) ** 2)) for k, c in centres.items()}
        w = {k: np.exp(-d) for k, d in dist.items()}
        s = sum(w.values())
        for L in (30, 60, 120):
            st = np.flatnonzero(v[:len(v) - L - 1] > 3)
            for a in rng.choice(st, min(40, len(st)), replace=False) if len(st) else []:
                t = a + 1 + np.arange(L)
                Z = np.c_[F[t], F[t] - F[a], np.full(L, v[a]), t - a]; Z[np.isinf(Z)] = np.nan
                p = {k: np.clip(v[a] + m.predict(Z), 0, None) for k, m in models.items()}
                p["average of experts"] = (p["IO expert"] + p["six expert"]) / 2
                p["routed experts"] = sum(w[k] / s * p[k] for k in ("IO expert", "six expert"))
                for arm, q in p.items():
                    out.append(dict(set=label, L=L, arm=arm, err=abs(q.sum() - v[t].sum()), dist=v[t].sum(), hard=abs(v[t[-1]] - v[a]) > 5))
    return pd.DataFrame(out)


if __name__ == "__main__":
    io = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
    train = {k: d for k, d in io.items() if k not in I.VALIDATION_DRIVES}
    val = {k: d for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    six = {os.path.basename(p)[:-4]: pd.read_pickle(p) for p in sorted(glob.glob(f"{config.T7}/drives10hz/[!.]*.pkl")) if os.path.basename(p)[:-4].split("__")[3] in ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11")}
    for k, d in six.items():
        six[k] = d[["ax", "ay", "az", "gx", "gy", "gz", "true_speed"]].assign(true_speed=lambda q: q.true_speed.interpolate(limit=30).fillna(0))
    comma = {os.path.basename(p)[:-4]: pd.read_pickle(p) for k in (3, 4) for p in sorted(glob.glob(f"{config.T7}/comma_drives_c{k}/[!.]*.pkl"))}
    comma = {f"{k}__{s}": g.reset_index(drop=True) for k, d in comma.items() for s, g in d.groupby("session") if len(g) > 3000}
    R_io, R_six, R_val, R_comma = X.build(train), X.build(six), X.build(val), X.build(comma)
    models = {}
    for name, rows in (("pooled", R_io + R_six), ("IO expert", R_io), ("six expert", R_six)):
        A, y = X.pairs(rows, False, np.random.default_rng(0)); A[np.isinf(A)] = np.nan
        models[name] = make().fit(A, y)
    centres = {"IO expert": stats(R_io), "six expert": stats(R_six)}
    D = pd.concat([evaluate(models, centres, R_val, "IO-VNBD validation", np.random.default_rng(1)), evaluate(models, centres, R_comma, "comma dev c3-c4", np.random.default_rng(1))])
    D.to_csv(common.HERE + "/out/exp53_experts.csv", index=False)
    f = lambda q: 100 * q.err.sum() / q.dist.sum()
    pd.set_option("display.width", 200)
    print(pd.concat({"all": D.groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L"), "hard": D[D.hard].groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L")}, axis=1).round(2).to_string())
