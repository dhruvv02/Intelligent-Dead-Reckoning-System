"""exp75: the owner's proposed speed pipeline, speed only, same data, windows and scoring as exp69 (distance error over 30/60/120 s).

Arms (tabular inputs [F(t), F(t) - F(a), v0, t - a] as exp69):
  HGB, XGBoost, Random Forest           exp69's settings, refitted here so every arm sees the same rows
  RF + XGB average                      plain mean of the two
  RF + XGB stacking                     a linear meta-model (non-negative weights + intercept) on out-of-fold predictions
  RF + XGB + HGB stacking               the same with three base models
  RF + XGB stacking, context meta       a small boosted meta-model that also sees v0 and t - a (lets the mix change with speed and time)
  motion classes -> XGB                 a Random Forest classifier of the motion state (stopped, accelerating, braking, cruising) from the 89 features
                                        of each second; its probabilities now and their change since the anchor are added to XGBoost's inputs
Out-of-fold: 3 folds grouped by recording, so a training row is never predicted by a model that saw its recording. Test sets are development
sets only (IO-VNBD validation, comma chunks 3-4). usage: ZOO_TABULAR=1 python3 lab/exp75_stacking.py"""
import os
import time

os.environ["ZOO_TABULAR"] = "1"
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

import exp69_speed_zoo as Z

OUT = Z.OUT
CLASSES = ("stopped", "accelerating", "braking", "cruising")


def make(name):
    return {"hgb": lambda: HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4),
            "xgb": lambda: xgb.XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=4),
            "rf": lambda: RandomForestRegressor(n_estimators=100, min_samples_leaf=20, max_features=0.33, max_samples=0.5, n_jobs=-1, random_state=4)}[name]()


def motion_labels(v):
    """Motion state per second from the true speed (labels only, for training): stopped under 0.5 m/s, else by the speed change over 2 s."""
    dv = (np.r_[v[1:], v[-1]] - np.r_[v[0], v[:-1]]) / 2
    lab = np.full(len(v), 3)
    lab[dv > 0.4] = 1
    lab[dv < -0.4] = 2
    lab[v < 0.5] = 0
    return lab


def class_probs(rows_fit, rows_out, groups_fit=None, folds=3):
    """Per-second class probabilities for every drive in rows_out, from a classifier on rows_fit (out-of-fold when rows_out is rows_fit)."""
    X = np.vstack([Zr for _, Zr, _ in rows_fit]); y = np.concatenate([motion_labels(v) for _, _, v in rows_fit])
    drive = np.concatenate([np.full(len(Zr), i) for i, (_, Zr, _) in enumerate(rows_fit)])
    rng = np.random.default_rng(7)
    clf = lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_features=0.3, max_samples=0.3, n_jobs=-1, random_state=4, class_weight="balanced_subsample")
    if rows_out is rows_fit:
        P = np.zeros((len(X), len(CLASSES)), np.float32)
        g = np.array([groups_fit[i] for i in drive])
        for tr, te in GroupKFold(folds).split(X, y, g):
            pick = rng.choice(tr, min(200000, len(tr)), replace=False)
            P[te] = clf().fit(X[pick], y[pick]).predict_proba(X[te])
        out, k = [], 0
        for _, Zr, _ in rows_fit:
            out.append(P[k:k + len(Zr)]); k += len(Zr)
        return out, None
    pick = rng.choice(len(X), min(200000, len(X)), replace=False)
    m = clf().fit(X[pick], y[pick])
    return [m.predict_proba(Zr).astype(np.float32) for _, Zr, _ in rows_out], m


def tab_plus(rows, probs, idx):
    """exp69's tabular inputs plus [P(t), P(t) - P(a)]."""
    base = Z.tab(rows, idx)
    extra = np.empty((len(idx), 2 * len(CLASSES)), np.float32)
    for k, (i, t, a) in enumerate(idx):
        extra[k] = np.r_[probs[i][t], probs[i][t] - probs[i][a]]
    return np.c_[base, extra]


if __name__ == "__main__":
    if not os.path.isdir(f"{Z.config.T7}/comma_drives_c3") or not os.path.isdir(f"{Z.config.T7}/drives10hz"):
        raise SystemExit(f"datasets not found under {Z.config.T7}: connect the T7")
    R_tr, R_val, R_comma = Z.data()
    T, mu, sd = Z.standardise(R_tr); V, _, _ = Z.standardise(R_val, mu, sd); Cm, _, _ = Z.standardise(R_comma, mu, sd)
    rng = np.random.default_rng(0)
    idx = Z.train_index(T, rng)
    rec_of = lambda name: Z.I.recording(name) if "__" not in name else "_".join(name.split("__")[:3])
    recs = np.array([rec_of(T[i][0]) for i in idx[:, 0]])
    held = set(np.random.default_rng(1).choice(np.unique(recs), max(1, len(np.unique(recs)) // 10), replace=False))
    is_va = np.array([r in held for r in recs])
    idx_tr = idx[~is_va]
    sub = np.random.default_rng(2).choice(len(idx_tr), min(240000, len(idx_tr)), replace=False)
    idx_tr = idx_tr[sub]
    groups = np.array([rec_of(T[i][0]) for i in idx_tr[:, 0]])
    Wv, Wc = Z.test_windows(V, np.random.default_rng(3)), Z.test_windows(Cm, np.random.default_rng(4))
    Xtr, ytr = Z.tab(T, idx_tr), Z.target(T, idx_tr)
    print("train pairs", len(ytr), "recordings", len(set(groups)), flush=True)

    t0 = time.time()
    folds = list(GroupKFold(3).split(Xtr, ytr, groups))
    full, oof = {}, {}
    for name in ("rf", "xgb", "hgb"):
        o = np.zeros(len(ytr), np.float32)
        for tr, te in folds:
            o[te] = make(name).fit(Xtr[tr], ytr[tr]).predict(Xtr[te])
        oof[name] = o
        full[name] = make(name).fit(Xtr, ytr)
        print(f"  {name}: out-of-fold MAE {np.abs(o - ytr).mean():.3f} m/s, {(time.time() - t0) / 60:.1f} min", flush=True)
    lin2 = LinearRegression(positive=True).fit(np.c_[oof["rf"], oof["xgb"]], ytr)
    lin3 = LinearRegression(positive=True).fit(np.c_[oof["rf"], oof["xgb"], oof["hgb"]], ytr)
    ctx = HGB(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, random_state=4).fit(np.c_[oof["rf"], oof["xgb"], Xtr[:, -2:]], ytr)
    print("  meta weights RF+XGB", np.round(lin2.coef_, 3), round(float(lin2.intercept_), 3), "| RF+XGB+HGB", np.round(lin3.coef_, 3), flush=True)

    probs_tr, _ = class_probs(T, T, groups_fit=[rec_of(n) for n, _, _ in T])
    probs_v, clf = class_probs(T, V)
    probs_c = [clf.predict_proba(Zr).astype(np.float32) for _, Zr, _ in Cm]
    lab_c = np.concatenate([motion_labels(v) for _, _, v in Cm]); pred_c = np.concatenate([p.argmax(1) for p in probs_c])
    print("  motion classifier accuracy on comma (unseen car):", round(float((lab_c == pred_c).mean()), 3), flush=True)
    xgb_motion = make("xgb").fit(tab_plus(T, probs_tr, idx_tr), ytr)
    probs_of = {"IO-VNBD validation": probs_v, "comma (unseen car)": probs_c}

    def base(rows, ix):
        X = Z.tab(rows, ix)
        return X, {n: m.predict(X) for n, m in full.items()}

    arms = {
        "HGB (ours)": lambda X, p, rows, ix, lab: p["hgb"],
        "XGBoost": lambda X, p, rows, ix, lab: p["xgb"],
        "Random Forest": lambda X, p, rows, ix, lab: p["rf"],
        "RF + XGB average": lambda X, p, rows, ix, lab: (p["rf"] + p["xgb"]) / 2,
        "RF + XGB stacking": lambda X, p, rows, ix, lab: lin2.predict(np.c_[p["rf"], p["xgb"]]),
        "RF + XGB + HGB stacking": lambda X, p, rows, ix, lab: lin3.predict(np.c_[p["rf"], p["xgb"], p["hgb"]]),
        "RF + XGB stacking, context meta": lambda X, p, rows, ix, lab: ctx.predict(np.c_[p["rf"], p["xgb"], X[:, -2:]]),
        "motion classes -> XGB": lambda X, p, rows, ix, lab: xgb_motion.predict(tab_plus(rows, probs_of[lab], ix)),
    }
    summary = []
    for rows, wins, label in ((V, Wv, "IO-VNBD validation"), (Cm, Wc, "comma (unseen car)")):
        ix = np.array([(i, t, a) for i, a, L in wins for t in range(a + 1, a + 1 + L)])
        X, p = base(rows, ix)
        cache = {}
        for arm, f in arms.items():
            pred = f(X, p, rows, ix, label)
            lookup = {tuple(r): k for k, r in enumerate(ix)}
            r, _ = Z.evaluate(lambda rows_, idx_, pred=pred, lookup=lookup: pred[[lookup[tuple(q)] for q in idx_]], rows, wins, label, arm)
            g = r.groupby("L")
            summary.append(dict(arm=arm, set=label, **{f"d{L}": 100 * g.get_group(L).err.sum() / g.get_group(L).dist.sum() for L in (30, 60, 120)}, speed_kmh=r.speed.mean()))
    S = pd.DataFrame(summary)
    S.to_csv(f"{OUT}/exp75_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.round(2).to_string(index=False))
