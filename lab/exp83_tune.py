"""exp83: tuning the anchored speed trees and giving them context, speed only, exp69 protocol (distance error over 30/60/120 s).

Why: speed is 74 % of the remaining error (7 Nov rides); the worst losses are big speed changes that the trees shrink towards small ones. The
anchored trees still use early settings (200 iterations, learning rate 0.08, 31 leaves, l2 1) that were never tuned systematically, and they see
only two moments (features now and at the anchor), not how the features evolved in between.
Arms:
  base                       v17's settings, inputs [F(t), F(t) - F(a), v0, t - a]
  tuned-*                    other HistGradientBoosting settings (more, slower iterations; larger leaves; stronger regularisation; feature subsampling)
  context                    base settings + [mean F over the last 10 s, mean F since the anchor - F(a)]
  context + best tuning      both
Train IO-VNBD training drives + six-phone; test IO-VNBD validation and comma chunks 3-4 (unseen car). usage: python3 lab/exp83_tune.py"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import exp69_speed_zoo as Z

OUT = Z.OUT
CONFIGS = {
    "base": dict(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0),
    "tuned-slow600": dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=31, l2_regularization=1.0),
    "tuned-leaf200": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=5.0),
    "tuned-small15": dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0),
    "tuned-big63": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0),
    "tuned-feat50": dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=5.0, max_features=0.5),
    "tuned-feat30": dict(max_iter=600, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=10.0, max_features=0.3),
}


def cumsums(rows):
    return [np.r_[np.zeros((1, Zr.shape[1]), np.float64), np.cumsum(Zr, 0, dtype=np.float64)] for _, Zr, _ in rows]


def tab_context(rows, cs, idx, recent=10):
    """exp69's inputs plus the mean of F over the last `recent` s and the mean of F since the anchor minus F(a)."""
    base = Z.tab(rows, idx)
    n = rows[0][1].shape[1]
    extra = np.empty((len(idx), 2 * n), np.float32)
    for k, (i, t, a) in enumerate(idx):
        c, Zr = cs[i], rows[i][1]
        lo = max(t - recent + 1, 0)
        extra[k, :n] = (c[t + 1] - c[lo]) / (t + 1 - lo)
        extra[k, n:] = (c[t + 1] - c[a + 1]) / max(t - a, 1) - Zr[a]
    return np.c_[base, extra]


if __name__ == "__main__":
    R_tr, R_val, R_comma = Z.data()
    T, mu, sd = Z.standardise(R_tr); V, _, _ = Z.standardise(R_val, mu, sd); Cm, _, _ = Z.standardise(R_comma, mu, sd)
    rng = np.random.default_rng(0)
    idx = Z.train_index(T, rng)
    recs = np.array([Z.I.recording(T[i][0]) if "__" not in T[i][0] else "_".join(T[i][0].split("__")[:3]) for i in idx[:, 0]])
    held = set(np.random.default_rng(1).choice(np.unique(recs), max(1, len(np.unique(recs)) // 10), replace=False))
    idx_tr = idx[~np.array([r in held for r in recs])]
    idx_tr = idx_tr[np.random.default_rng(2).choice(len(idx_tr), min(240000, len(idx_tr)), replace=False)]
    Wv, Wc = Z.test_windows(V, np.random.default_rng(3)), Z.test_windows(Cm, np.random.default_rng(4))
    y = Z.target(T, idx_tr)
    X_plain = Z.tab(T, idx_tr)
    csT, csV, csC = cumsums(T), cumsums(V), cumsums(Cm)
    X_ctx = tab_context(T, csT, idx_tr)
    print("train pairs", len(y), flush=True)
    summary = []

    def score(name, model, context):
        cs_of = {"IO-VNBD validation": csV, "comma (unseen car)": csC}
        for rows, wins, label in ((V, Wv, "IO-VNBD validation"), (Cm, Wc, "comma (unseen car)")):
            pred = (lambda r, ix, cs=cs_of[label]: model.predict(tab_context(r, cs, ix))) if context else (lambda r, ix: model.predict(Z.tab(r, ix)))
            res, _ = Z.evaluate(pred, rows, wins, label, name)
            g = res.groupby("L")
            summary.append(dict(arm=name, set=label, **{f"d{L}": 100 * g.get_group(L).err.sum() / g.get_group(L).dist.sum() for L in (30, 60, 120)},
                                hard60=100 * res[(res.L == 60) & res.hard].err.sum() / max(res[(res.L == 60) & res.hard].dist.sum(), 1)))
        print(pd.DataFrame(summary[-2:]).round(2).to_string(index=False), flush=True)

    for name, cfg in CONFIGS.items():
        t0 = time.time()
        score(name, HGB(random_state=4, **cfg).fit(X_plain, y), False)
        print(f"  {name} {(time.time() - t0) / 60:.1f} min", flush=True)
    score("context", HGB(random_state=4, **CONFIGS["base"]).fit(X_ctx, y), True)
    S = pd.DataFrame(summary)
    io, cm = S[S.set.str.startswith("IO")].set_index("arm"), S[S.set.str.startswith("comma")].set_index("arm")
    best = (io.d60 + cm.d60).drop("context").idxmin()
    print("best tuning by IO + comma at 60 s:", best, flush=True)
    if best != "base":
        score(f"context + {best}", HGB(random_state=4, **CONFIGS[best]).fit(X_ctx, y), True)
    S = pd.DataFrame(summary)
    S.to_csv(f"{OUT}/exp83_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.round(2).to_string(index=False))
