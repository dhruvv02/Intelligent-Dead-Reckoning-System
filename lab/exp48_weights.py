"""exp48, speed alone: give training pairs with large speed changes more weight, so the trees stop expecting steady speed.
Weight = 1 + alpha * |dv| / 5 m/s. Same data and scoring as exp40/43 (IO-VNBD validation, comma chunks 3-4 development).
usage: python3 lab/exp48_weights.py"""
import glob
import os

import common
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
import idr_all_in_one_new as I
import exp40_forward as X

if __name__ == "__main__":
    io = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
    train = {k: d for k, d in io.items() if k not in I.VALIDATION_DRIVES}
    val = {k: d for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    six = {os.path.basename(p)[:-4]: pd.read_pickle(p) for p in sorted(glob.glob(f"{config.T7}/drives10hz/[!.]*.pkl")) if os.path.basename(p)[:-4].split("__")[3] in ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11")}
    for k, d in six.items():
        six[k] = d[["ax", "ay", "az", "gx", "gy", "gz", "true_speed"]].assign(true_speed=lambda q: q.true_speed.interpolate(limit=30).fillna(0))
    comma = {os.path.basename(p)[:-4]: pd.read_pickle(p) for k in (3, 4) for p in sorted(glob.glob(f"{config.T7}/comma_drives_c{k}/[!.]*.pkl"))}
    comma = {f"{k}__{s}": g.reset_index(drop=True) for k, d in comma.items() for s, g in d.groupby("session") if len(g) > 3000}
    R_train, R_val, R_comma = X.build({**train, **six}), X.build(val), X.build(comma)
    A, y = X.pairs(R_train, False, np.random.default_rng(0)); A[np.isinf(A)] = np.nan
    res = []
    for alpha in (0.0, 0.5, 1.0, 2.0, 4.0):
        w = 1 + alpha * np.abs(y) / 5.0
        m = HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4).fit(A, y, sample_weight=w)
        for rows, label in ((R_val, "IO-VNBD validation"), (R_comma, "comma dev c3-c4")):
            r = X.score(m, rows, False, np.random.default_rng(1), label); r["arm"] = f"alpha {alpha:g}"; res.append(r)
    D = pd.concat(res); D.to_csv(common.HERE + "/out/exp48_weights.csv", index=False)
    f = lambda q: 100 * q.err.sum() / q.dist.sum()
    pd.set_option("display.width", 200)
    print(pd.concat({"all": D.groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L"), "hard": D[D.hard].groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L")}, axis=1).round(2).to_string())
