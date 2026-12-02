"""exp36: full-system variants on IO-VNBD validation drives (method "6 FULL+map", practice outages and carry-forward on, as in the frozen v16 run).
All variants share exp34's training recipe (IO-VNBD training drives + six-phone features), so they compare fairly with each other.
fit KIND   : hgb (baseline), lgb (LightGBM everywhere), xgb (XGBoost everywhere), ens (5 seeds averaged, feature subsampling)
full KIND [sigma=S] [epi=K] : run the validation drives; sigma scales the speed sigma; epi adds K x the between-seed spread (ens only).
Test drives are never touched."""
import os
import pickle
import sys
import time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import engine_v11
import exp34_random_forest as E
import idr_all_in_one_new as I
import practice

OUT = common.HERE + "/out"


class Ens:
    """Average of several boosted models with different seeds. `spread` holds the between-model standard deviation of the last call."""

    def __init__(self, make, n=5):
        self.parts = [make(s) for s in range(n)]

    def fit(self, X, y):
        self.parts = [p.fit(X, y) for p in self.parts]
        return self

    def predict(self, X):
        P = np.stack([p.predict(X) for p in self.parts])
        self.spread = P.std(0)
        return P.mean(0)

    def predict_proba(self, X):
        return np.mean([p.predict_proba(X) for p in self.parts], axis=0)


class Mix:
    """Average of different learners (exp70: boosted trees + random forest)."""

    def __init__(self, parts):
        self.parts = parts

    def fit(self, X, y):
        self.parts = [p.fit(X, y) for p in self.parts]
        return self

    def predict(self, X):
        return np.mean([p.predict(X) for p in self.parts], axis=0)

    def predict_proba(self, X):
        return np.mean([p.predict_proba(X) for p in self.parts], axis=0)


def factories(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGB
    if kind == "lgb":
        import lightgbm as lgb
        reg = lambda **kw: lgb.LGBMRegressor(n_estimators=kw.get("max_iter", 200), learning_rate=kw.get("learning_rate", 0.08), num_leaves=31, reg_lambda=1.0, verbose=-1, random_state=kw.get("random_state", 0), n_jobs=8)
        cls = lambda **kw: lgb.LGBMClassifier(n_estimators=kw.get("max_iter", 150), learning_rate=kw.get("learning_rate", 0.1), num_leaves=31, verbose=-1, random_state=kw.get("random_state", 0), n_jobs=8)
    elif kind == "lgb600":
        import lightgbm as lgb
        reg = lambda **kw: lgb.LGBMRegressor(n_estimators=3 * kw.get("max_iter", 200), learning_rate=kw.get("learning_rate", 0.08) / 2, num_leaves=31, reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=kw.get("random_state", 0), n_jobs=8)
        cls = lambda **kw: lgb.LGBMClassifier(n_estimators=kw.get("max_iter", 150), learning_rate=kw.get("learning_rate", 0.1), num_leaves=31, verbose=-1, random_state=kw.get("random_state", 0), n_jobs=8)
    elif kind == "xgb":
        import xgboost as xgb
        reg = lambda **kw: xgb.XGBRegressor(n_estimators=kw.get("max_iter", 200), learning_rate=kw.get("learning_rate", 0.08), max_depth=6, reg_lambda=1.0, tree_method="hist", n_jobs=8, random_state=kw.get("random_state", 0))
        cls = lambda **kw: xgb.XGBClassifier(n_estimators=kw.get("max_iter", 150), learning_rate=kw.get("learning_rate", 0.1), max_depth=6, tree_method="hist", n_jobs=8, random_state=kw.get("random_state", 0))
    elif kind in ("rf", "blend"):
        import exp34_random_forest as E2
        rfr = lambda **kw: E2.Forest(seed=kw.get("random_state", 0))
        rfc = lambda **kw: E2.Forest(classify=True, seed=kw.get("random_state", 0))
        if kind == "rf":
            reg, cls = rfr, rfc
        else:                                  # half boosted trees, half random forest: average of the two predictions
            reg = lambda **kw: Mix([HGB(**kw), rfr(**kw)])
            cls = lambda **kw: Mix([HGC(**kw), rfc(**kw)])
    elif kind == "ens":
        reg = lambda **kw: Ens(lambda s: HGB(**{**kw, "random_state": 100 * kw.get("random_state", 0) + s, "max_features": 0.8}))
        cls = lambda **kw: Ens(lambda s: HGC(**{**kw, "random_state": 100 * kw.get("random_state", 0) + s, "max_features": 0.8}))
    else:
        return None
    return reg, cls


def install_hsig():
    """kind hsig: besides the per-second table, learn sigma from the inputs: boosted trees on log|out-of-fold residual|, scaled so that z has RMS 1."""
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    from sklearn.model_selection import GroupKFold
    plain = I.SpeedModels._fit_anchored

    def _fit_anchored(self, X, y, names):
        plain(self, X, y, names)
        A, dv, groups = I.anchored_pairs(X[self.columns], y, names)
        oof = np.zeros(len(dv))
        for tr, te in GroupKFold(n_splits=2).split(A, dv, groups):
            oof[te] = HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=5).fit(A[tr], dv[tr]).predict(A[te])
        r = np.abs(oof - dv)
        self.hsig = HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, random_state=9).fit(A, np.log(r + 0.1))
        z = r / np.exp(self.hsig.predict(A))
        self.hsig_scale = float(np.sqrt(np.mean(z ** 2)))
    I.SpeedModels._fit_anchored = _fit_anchored


def augment_table(X, y, names, roads, copies=2, seed=0):
    """exp52 augmentation for the full speed system: each recording's rows copied with rescaled vibration levels; copies keep the recording
    name (plus a suffix that recording() ignores), so cross-validation never splits a recording from its copies."""
    import exp52_trend_aug as A
    rng = np.random.default_rng(seed)
    Xs, ys, ns = [X], [y], [names]
    for name in np.unique(names):
        m = names == name
        for c in range(copies):
            Xs.append(A.augment(X[m].reset_index(drop=True), rng)); ys.append(y[m]); new = f"{name}~a{c}"
            ns.append(np.array([new] * int(m.sum())))
            if roads is not None and name in roads:
                roads[new] = roads[name]
    plain_rec = I.recording
    I.recording = lambda n: plain_rec(n.split("~a")[0])
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(ns), roads


def fit(kind):
    X, y, names, roads, train, _ = E.training_table()
    if kind == "aug":
        X, y, names, roads = augment_table(X, y, names, roads)
        print("augmented rows", len(y), flush=True)
    if kind == "hsig":
        install_hsig()
    if kind in ("big63", "leaf200"):                                  # exp84: tuned anchored trees
        import exp84_tuned
        exp84_tuned.install(kind)
    if kind in ("stackctx", "motion"):                                # exp76: RF + XGB context stacking, or motion-state inputs (anchored model only)
        import exp76_stack_models
        exp76_stack_models.install(kind)
    f = factories(kind)
    if f:
        I.HistGradientBoostingRegressor, I.HistGradientBoostingClassifier = f
    t0 = time.time()
    m = I.SpeedModels().fit(X, y, names, roads)
    m.gyro_prior = I.learn_gyro_prior(train)
    with open(f"{OUT}/exp36_{kind}.pkl", "wb") as fh:
        pickle.dump(m, fh)
    print(kind, "fitted in", round((time.time() - t0) / 60, 1), "min", flush=True)


def patch(sigma_scale, epi):
    plain = I.SpeedModels.predict_anchored

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        speed, sigma = plain(self, F, start_row, v0, n_seconds, relative)
        if getattr(self, "hsig", None) is not None and not relative:
            n = len(speed)
            t = start_row + np.arange(1, n + 1)
            rows = np.c_[F[t], F[t] - F[start_row], np.full(n, v0), t - start_row]
            sigma = self.hsig_scale * np.exp(self.hsig.predict(rows))
        if epi > 0:
            model = self.relative if relative else self.anchored
            spread = getattr(model, "spread", None)
            if spread is not None and len(spread) == len(sigma):
                sigma = np.sqrt(sigma ** 2 + (epi * spread) ** 2)
        return speed, sigma * sigma_scale
    I.SpeedModels.predict_anchored = predict_anchored


def job(a):
    name, mode, idx, kind, sigma_scale, epi = a
    if os.environ.get("EXP_K_MIX"):                               # exp50 also on IO-VNBD validation
        share, widesd = (float(x) for x in os.environ["EXP_K_MIX"].split(","))
        plain_init = I.MapParticleFilter.__init__

        def init(self, road, x, y, heading, pos_sd, rng, speed_sd=None, use_heading=True):
            plain_init(self, road, x, y, heading, pos_sd, rng, speed_sd, use_heading)
            if getattr(self, "k", None) is not None and len(self.k):
                wide = rng.random(len(self.k)) < share
                self.k[wide] = np.clip(rng.normal(1.0, widesd, int(wide.sum())), 0.3, 2.0)
        I.MapParticleFilter.__init__ = init
    engine_v11.install(); engine_v11.install_gravity_yaw(); engine_v11.install_own_stop(); engine_v11.install_good_anchor(); engine_v11.install_carry_forward()
    patch(sigma_scale, epi)
    if os.environ.get("EXP_ROADHEAD"):                            # exp87: the road map feeds the heading back
        import exp87_road_heading
        exp87_road_heading.install()
    if os.environ.get("EXP_HEADING"):                             # exp86: heading from the GPS track at low speed (track | course)
        import exp86_heading
        exp86_heading.install(os.environ["EXP_HEADING"])
    if os.environ.get("EXP_TURNS"):                               # exp81: junction turns as fixed points in the map filter
        import exp81_turn_landmarks
        exp81_turn_landmarks.install()
    if os.environ.get("EXP_TABPFN"):                              # exp79: TabPFN in-context correction instead of the practice mean (before exp58)
        import exp79_tabpfn
        exp79_tabpfn.install()
    if os.environ.get("EXP_ANALOG"):                              # exp58: gated analog speed matching
        import exp58_analog
        exp58_analog.install(*(float(x) for x in os.environ["EXP_ANALOG"].split(",")))
    if os.environ.get("EXP_ASTOP"):                               # exp78: analog stop detection (max | override)
        import exp78_analog_stop
        exp78_analog_stop.install(os.environ["EXP_ASTOP"])
    if os.environ.get("EXP_SELECTOR_LOG"):                        # exp51: record map-trust evidence on IO-VNBD validation
        import exp51_selector
        exp51_selector.install()
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in E.KEEP}
    d = pd.read_pickle(config.DRIVES_FILE)[name]
    with open(f"{OUT}/exp36_{kind}.pkl", "rb") as fh:
        models = pickle.load(fh)
    if mode == "1hz":
        d = I.simulate_1hz_phone_gps(d, seed=idx)
    g = d.copy()
    if (g.gps_lat != 0).all():
        g["true_lat"], g["true_lon"] = g["gps_lat"], g["gps_lon"]
    models = practice.PracticeModels(models, d["gps_speed"].values[::I.HZ].astype(float), I.road_track(name, g))
    rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), E.N_STARTS)
    r = pd.DataFrame(rows); r["mode"] = mode
    return r


def summary(r):
    q = r[r.method == "6 FULL+map"]
    f = lambda g: pd.Series(dict(n=len(g), med=g.drift_pct.median(), tot=100 * g.error_m.sum() / g.distance_m.sum(), u10=100 * (g.drift_pct < 10).mean(), p95_m=g.error_m.quantile(.95), max_m=g.error_m.max()))
    return q.groupby(["mode", "tunnel_s"]).apply(f, include_groups=False).round(1).unstack("tunnel_s")


def full(kind, sigma_scale=1.0, epi=0.0, workers=8):
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    jobs = [(n, m, order.index(n), kind, sigma_scale, epi) for n in names for m in ("1hz", "phone")]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        r = pd.concat(list(pool.map(job, jobs)), ignore_index=True)
    tag = f"{kind}_s{sigma_scale}_e{epi}" + ("_sel" if os.environ.get("EXP_SELECTOR_LOG") else "") + ("_keep" if os.environ.get("EXP_KEEP") else "") + (f"_an{os.environ['EXP_ANALOG'].replace(',', '-')}" if os.environ.get("EXP_ANALOG") else "") + ("v" if os.environ.get("EXP_ANALOG_VIB") == "1" else "") + (f"h{os.environ['EXP_ANALOG_HISTORY']}" if os.environ.get("EXP_ANALOG_HISTORY") else "") + "".join(f"_{k[11:].lower()}{os.environ[k]}" for k in ("EXP_ANALOG_METRIC", "EXP_ANALOG_FUSE", "EXP_ANALOG_SMOOTH", "EXP_ANALOG_SLOW", "EXP_ANALOG_ONLY_SLOW", "EXP_ANALOG_ADAPT") if os.environ.get(k)) + "".join(f"_{k[4:].lower()}{os.environ[k]}" for k in ("EXP_ASTOP", "EXP_TABPFN", "EXP_TURNS", "EXP_HEADING", "EXP_ROADHEAD") if os.environ.get(k)) + (f"_T{os.environ['EXP_ANALOG_TAG']}" if os.environ.get("EXP_ANALOG_TAG") else "") + (f"_k{os.environ['EXP_K_MIX'].replace(',', '-')}" if os.environ.get("EXP_K_MIX") else "")
    r.to_csv(f"{OUT}/exp36_full_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(tag, "in", round((time.time() - t0) / 60, 1), "min\n" + summary(r).to_string(), flush=True)


if __name__ == "__main__":
    cmd, kind = sys.argv[1], sys.argv[2]
    opts = dict(a.split("=") for a in sys.argv[3:])
    if cmd == "fit":
        fit(kind)
    else:
        full(kind, float(opts.get("sigma", 1)), float(opts.get("epi", 0)))
