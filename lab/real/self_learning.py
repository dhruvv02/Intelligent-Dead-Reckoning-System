"""exp38: can the speed model teach itself during a ride, using the phone's own GPS as the teacher?
Each ride is tested with a base model trained without it. At each test anchor a, a small residual model is fitted only on pairs
from this ride's GPS before a (minus a gap, so the tested window is never seen), and added with shrinkage alpha.
Safeguard: the correction is used only if it would have improved practice windows just before a (held out from its own fit).
Scores distance over 30 and 60 s from a known speed. usage: python3 self_learning.py DATA.pkl OUT.csv"""
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE)]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
from idr.models import load_models


class B:
    """The same ride features, stretches and training pairs as rf_rides.py (copied, because that script runs on import)."""

    @staticmethod
    def stretches(v, n):
        e = np.flatnonzero(np.diff(np.r_[0, np.isfinite(v).astype(int), 0]))
        return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n]

    @staticmethod
    def pairs(rs, seed=0):
        rng = np.random.default_rng(seed)
        Xs, ys = [], []
        for r in rs:
            Z, v = r["Z"], r["v"]
            for s, e in B.stretches(v, 8):
                for a in range(s, e - 2, 2):
                    ts = np.arange(a + 1, min(a + 61, e))
                    if len(ts) > 8:
                        ts = np.sort(rng.choice(ts, 8, replace=False))
                    Xs.append(np.c_[Z[ts], Z[ts] - Z[a], np.full(len(ts), v[a]), ts - a])
                    ys.append(v[ts] - v[a])
        return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


R = pickle.load(open(sys.argv[1], "rb"))
_cols = load_models(config.OUT / "trees_final.pkl").columns
for _r in R:
    _r["Z"] = np.c_[_r["F"][:, [_r["columns"].index(c) for c in _cols]], _r["H"]].astype(np.float32)
    _r["Z"][np.isinf(_r["Z"])] = np.nan


def base_model():
    return HGB(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=2.0, random_state=0)


def pairs_upto(r, end, rng, horizon=60):
    """Anchored pairs whose anchor and target both lie before `end`."""
    Z, v = r["Z"], r["v"]
    Xs, ys = [], []
    for s, e in B.stretches(v[:end], 8):
        for a in range(s, e - 2, 2):
            ts = np.arange(a + 1, min(a + horizon + 1, e))
            if len(ts) > 8:
                ts = np.sort(rng.choice(ts, 8, replace=False))
            Xs.append(np.c_[Z[ts], Z[ts] - Z[a], np.full(len(ts), v[a]), ts - a])
            ys.append(v[ts] - v[a])
    return (np.vstack(Xs).astype(np.float32), np.concatenate(ys)) if Xs else (None, None)


def run():
    rows = []
    for k, r in enumerate(R):
        rng = np.random.default_rng(k)
        A, y = B.pairs([q for j, q in enumerate(R) if j != k])
        base = base_model().fit(A, y)
        Z, v = r["Z"], r["v"]
        for L in (30, 60):
            for s, e in B.stretches(v, L + 1):
                for a in range(s, e - L, 10):
                    if v[a] <= 2 or a < 120:                  # needs 2 minutes of this ride before learning
                        continue
                    t = np.arange(a + 1, a + 1 + L)
                    X = np.c_[Z[t], Z[t] - Z[a], np.full(L, v[a]), t - a].astype(np.float32)
                    p0 = base.predict(X)
                    out = dict(ride=r["name"][-8:], L=L, a=a, dist=v[t].sum(), base=abs(np.clip(v[a] + p0, 0, None).sum() - v[t].sum()))
                    Xp, yp = pairs_upto(r, a, rng)
                    if Xp is not None and len(yp) > 200:
                        cut = int(len(yp) * 0.8)                # the most recent 20 % checks the correction
                        res = yp - base.predict(Xp)
                        corr = HGB(max_iter=40, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=5.0, random_state=0).fit(Xp[:cut], res[:cut])
                        for alpha in (0.3, 0.6, 1.0):
                            check = np.abs(res[cut:] - alpha * corr.predict(Xp[cut:])).mean() < np.abs(res[cut:]).mean()
                            p = p0 + alpha * corr.predict(X)
                            out[f"a{alpha}"] = abs(np.clip(v[a] + p, 0, None).sum() - v[t].sum())
                            out[f"a{alpha}_guard"] = out[f"a{alpha}"] if check else out["base"]
                    rows.append(out)
        print("done", r["name"][-8:], flush=True)
    D = pd.DataFrame(rows).dropna()
    D.to_csv(sys.argv[2], index=False)
    cols = ["base"] + [c for c in D.columns if c.startswith("a0") or c.startswith("a1")]
    pd.set_option("display.width", 200)
    print(D.groupby("L").apply(lambda q: pd.Series({c: 100 * q[c].sum() / q.dist.sum() for c in cols} | {"windows": len(q)}), include_groups=False).round(2).to_string())
    by = D[D.L == 30].groupby("ride").apply(lambda q: pd.Series({c: 100 * q[c].sum() / q.dist.sum() for c in ["base", "a0.6_guard", "a1.0_guard"]}), include_groups=False).round(1)
    print(by.to_string())


if __name__ == "__main__":
    run()
