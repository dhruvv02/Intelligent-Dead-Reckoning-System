"""exp35: which learner should read anchored speed? Same 180 inputs, same training drives (IO-VNBD training drives + six-phone), same IO-VNBD validation windows as exp34.
Scores distance over 30/60/120 s from a known speed (speed model alone), speed error, fit time, file size and time per prediction.
usage: python3 lab/exp35_algorithms.py [arm ...]   (no arms: all). Test drives are never touched."""
import os
import pickle
import sys
import time

import common
import numpy as np
import pandas as pd

import exp34_random_forest as E
import idr_all_in_one_new as I

OUT = common.HERE + "/out"


def arms():
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor as HGB
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    clean = lambda: SimpleImputer(strategy="median")
    return {
        "hgb (ours)": lambda: HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4),
        "hgb 600, lr .04": lambda: HGB(max_iter=600, learning_rate=0.04, max_leaf_nodes=31, l2_regularization=1.0, random_state=4),
        "lightgbm": lambda: lgb.LGBMRegressor(n_estimators=200, learning_rate=0.08, num_leaves=31, reg_lambda=1.0, verbose=-1, random_state=4, n_jobs=8),
        "lightgbm 600 bagged": lambda: lgb.LGBMRegressor(n_estimators=600, learning_rate=0.04, num_leaves=31, reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=4, n_jobs=8),
        "lightgbm dart": lambda: lgb.LGBMRegressor(boosting_type="dart", n_estimators=300, learning_rate=0.08, num_leaves=31, verbose=-1, random_state=4, n_jobs=8),
        "xgboost": lambda: xgb.XGBRegressor(n_estimators=200, learning_rate=0.08, max_depth=6, reg_lambda=1.0, tree_method="hist", n_jobs=8, random_state=4),
        "xgboost 600 bagged": lambda: xgb.XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=4),
        "catboost": lambda: CatBoostRegressor(iterations=600, learning_rate=0.08, depth=6, verbose=0, random_seed=4, thread_count=8),
        "extra trees": lambda: _ET(),
        "ridge (linear)": lambda: make_pipeline(clean(), StandardScaler(), Ridge(alpha=10.0)),
        "mlp 256-128": lambda: make_pipeline(clean(), StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), early_stopping=True, max_iter=60, random_state=4)),
    }


class _ET(E.Forest):
    def __init__(self):
        from sklearn.ensemble import ExtraTreesRegressor
        self.model = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=20, max_features=0.33, max_samples=0.5, bootstrap=True, n_jobs=-1, random_state=4)


def main(only):
    X, y, names, roads, train, drives = E.training_table()
    A, dv, groups = I.anchored_pairs(X, y, names)
    A = A.astype(np.float32); A[np.isinf(A)] = np.nan
    val = {k: d for k, d in drives.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    Vt, Vy, Vn = I.training_table(val)
    rng = np.random.default_rng(34)
    tests = []
    for n in sorted(val):
        m = Vn == n
        F, v = Vt[m].values, Vy[m]
        for L in (30, 60, 120):
            starts = np.flatnonzero(v[:len(v) - L - 1] > 3)
            if len(starts):
                for a in rng.choice(starts, min(40, len(starts)), replace=False):
                    tests.append((n, L, F, v, int(a)))
    print("training rows", len(dv), "validation windows", len(tests), flush=True)
    rows, summary = [], []
    for name, make in arms().items():
        if only and not any(o in name for o in only):
            continue
        t0 = time.time()
        m = make().fit(A, dv)
        fit_s = time.time() - t0
        size = len(pickle.dumps(m)) / 1e6
        one = A[:1].copy()
        t0 = time.time()
        for _ in range(200):
            m.predict(one)
        single_ms = (time.time() - t0) / 200 * 1e3
        res = []
        for n, L, F, v, a in tests:
            t = a + 1 + np.arange(L)
            Z = np.c_[F[t], F[t] - F[a], np.full(L, v[a]), t - a].astype(np.float32); Z[np.isinf(Z)] = np.nan
            p = np.clip(v[a] + m.predict(Z), 0, None)
            res.append(dict(arm=name, L=L, drive=n, dist_err=abs(p.sum() - v[t].sum()), dist=v[t].sum(), speed_err=np.abs(p - v[t]).mean()))
        R = pd.DataFrame(res); rows.append(R)
        g = R.groupby("L"); tot = (100 * g.dist_err.sum() / g.dist.sum()).round(2)
        summary.append(dict(arm=name, d30=tot[30], d60=tot[60], d120=tot[120], speed_kmh=round(R.speed_err.mean() * 3.6, 2), fit_s=round(fit_s), size_mb=round(size, 2), ms_per_call=round(single_ms, 2)))
        print(summary[-1], flush=True)
        pd.concat(rows).to_csv(OUT + "/exp35_windows.csv", index=False)
        pd.DataFrame(summary).to_csv(OUT + "/exp35_summary.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
