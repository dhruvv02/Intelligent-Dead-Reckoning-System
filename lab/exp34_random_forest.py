"""exp34: would a random forest beat our gradient-boosted trees? Same features, same training drives, same validation drives.
sample : speed only, the anchored model on IO-VNBD validation drives, several forest settings, with model size and work per prediction.
fit    : trains every model in the speed system with one kind of tree. usage: exp34_random_forest.py fit hgb|rf
full   : full system on the validation drives, judged by method "6 FULL+map". usage: exp34_random_forest.py full hgb|rf
rides  : our own rides, each tested with models that never saw it. usage: exp34_random_forest.py rides SPEED_DATA.pkl
Test drives are never touched."""
import glob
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
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestClassifier, RandomForestRegressor

import config
import engine_v11
import idr_all_in_one_new as I
import practice

OUT = common.HERE + "/out"
CACHE = OUT + "/exp34_pairs.npz"
RF_DEFAULT = dict(n_estimators=100, min_samples_leaf=20, max_features=0.33, max_samples=0.5)
N_STARTS = 30
KEEP = tuple(os.environ.get("EXP_KEEP", "2 gyro|5 FULL|6 FULL+map").split("|"))     # EXP_KEEP adds methods, e.g. "8 vehicle speed+map"


class Forest:
    """A random forest with the same calls as the boosted trees. Forests refuse infinity, which the boosted trees accept, so it becomes missing."""

    def __init__(self, classify=False, seed=0, **kw):
        self.model = (RandomForestClassifier if classify else RandomForestRegressor)(n_jobs=-1, random_state=seed, **{**RF_DEFAULT, **kw})

    @staticmethod
    def clean(X):
        X = np.asarray(X, dtype=np.float32).copy()
        X[np.isinf(X)] = np.nan
        return X

    def fit(self, X, y):
        self.model.fit(self.clean(X), y)
        self.model.n_jobs = 1
        return self

    def predict(self, X):
        return self.model.predict(self.clean(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.clean(X))




def forest_stats(f, X):
    X = Forest.clean(X[:500]); nodes = sum(e.tree_.node_count for e in f.model.estimators_)
    visits = np.mean([e.decision_path(X).sum() / len(X) for e in f.model.estimators_]) * len(f.model.estimators_)
    return nodes, visits


def boost_stats(m, X):
    nodes = sum(p.nodes.shape[0] for it in m._predictors for p in it)
    X = np.asarray(X[:500], dtype=float)
    total = 0
    for it in m._predictors:
        for p in it:
            n = p.nodes
            for row in X:
                i = 0
                while not n["is_leaf"][i]:
                    v = row[n["feature_idx"][i]]
                    total += 1
                    if np.isnan(v):
                        i = n["left"][i] if n["missing_go_to_left"][i] else n["right"][i]
                    elif v <= n["num_threshold"][i]:
                        i = n["left"][i]
                    else:
                        i = n["right"][i]
                total += 1
    return nodes, total / len(X)


def training_table():
    """IO-VNBD training drives plus the six-phone features, the recipe of the frozen v16 run, without comma, which is on the T7."""
    drives = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
    train = {k: d for k, d in drives.items() if k not in I.VALIDATION_DRIVES}
    X, y, names = I.training_table(train)
    roads = {n: I.road_track(n, d) for n, d in train.items()}
    eF, ev, en = [], [], []
    for path in sorted(glob.glob(str(config.OUT / "hirate" / "*.npz"))):
        name = os.path.basename(path)[:-4]
        if name.split("__")[3] in ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11"):
            with np.load(path, allow_pickle=False) as z:
                F, v = z["F"], z["v"]
            v = pd.Series(v).interpolate(limit=3).values
            keep = np.isfinite(v)
            eF.append(F[keep]); ev.append(v[keep]); en += [name] * int(keep.sum())
            roads[name] = np.full((keep.sum() + 1, I.N_ROAD_FEATURES), np.nan, dtype=np.float32)
    columns = pd.read_pickle(config.DATASET_FILE)["columns"]
    eX = pd.DataFrame(np.vstack(eF), columns=columns)
    I.recording = (lambda original: lambda n: "_".join(n.split("__")[:3]) if "__" in n else original(n))(I.recording)
    X = pd.concat([X, eX[X.columns]], ignore_index=True)
    return X, np.r_[y, np.concatenate(ev)], np.r_[names, np.array(en)], roads, train, drives


def sample():
    X, y, names, roads, train, drives = training_table()
    A, dv, groups = I.anchored_pairs(X, y, names)
    print("training rows", len(dv), "columns", A.shape[1], flush=True)
    # validation: distance driven over 30, 60, 120 s from a known speed, on the speed model alone
    val = {k: d for k, d in drives.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    Vt, Vy, Vn = I.training_table(val)
    rows = []
    rng = np.random.default_rng(34)
    tests = []
    for n in sorted(val):
        m = Vn == n
        F, v = Vt[m].values, Vy[m]
        for L in (30, 60, 120):
            starts = np.flatnonzero((v[:len(v) - L - 1] > 3))
            if len(starts):
                for a in rng.choice(starts, min(40, len(starts)), replace=False):
                    tests.append((n, L, F, v, int(a)))
    arms = {"boosted trees": lambda: HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4)}
    for leaf in (5, 20, 50):
        for mf in (0.33, 1.0):
            arms[f"forest, 100 trees, leaf {leaf}, features {mf}"] = lambda leaf=leaf, mf=mf: Forest(min_samples_leaf=leaf, max_features=mf)
    arms["forest, 300 trees, leaf 20, features 0.33"] = lambda: Forest(n_estimators=300)
    for name, make in arms.items():
        t0 = time.time()
        m = make().fit(A, dv)
        fit_s = time.time() - t0
        size = len(pickle.dumps(m)) / 1e6
        nodes, visits = boost_stats(m, A) if isinstance(m, HGB) else forest_stats(m, A)
        t0 = time.time()
        res = []
        for n, L, F, v, a in tests:
            t = a + 1 + np.arange(L)
            p = np.clip(v[a] + m.predict(np.c_[F[t], F[t] - F[a], np.full(L, v[a]), t - a]), 0, None)
            res.append(dict(arm=name, L=L, drive=n, dist_err=abs(p.sum() - v[t].sum()), dist=v[t].sum(), speed_err=np.abs(p - v[t]).mean()))
        pred_s = time.time() - t0
        R = pd.DataFrame(res)
        rows.append(R)
        g = R.groupby("L")
        tot = (100 * g.dist_err.sum() / g.dist.sum()).round(2).tolist()
        print(f"{name:44s} distance error 30/60/120 s {tot}  speed err {R.speed_err.mean() * 3.6:.2f} km/h  fit {fit_s:.0f} s  size {size:.1f} MB  nodes {nodes}  visits per row {visits:.0f}", flush=True)
    pd.concat(rows).to_csv(OUT + "/exp34_sample.csv", index=False)


def fit(kind):
    X, y, names, roads, train, _ = training_table()
    if kind == "rf":
        I.HistGradientBoostingRegressor = lambda **kw: Forest(seed=kw.get("random_state", 0))
        I.HistGradientBoostingClassifier = lambda **kw: Forest(classify=True, seed=kw.get("random_state", 0))
    t0 = time.time()
    m = I.SpeedModels().fit(X, y, names, roads)
    m.gyro_prior = I.learn_gyro_prior(train)
    path = f"{OUT}/exp34_{kind}.pkl"
    with open(path, "wb") as f:
        pickle.dump(m, f)
    print(kind, "fitted in", round((time.time() - t0) / 60, 1), "min, file", round(os.path.getsize(path) / 1e6), "MB", flush=True)


def job(a):
    name, mode, idx, kind = a
    engine_v11.install()
    engine_v11.install_gravity_yaw()
    engine_v11.install_own_stop()
    engine_v11.install_good_anchor()
    engine_v11.install_carry_forward()
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in KEEP}
    d = pd.read_pickle(config.DRIVES_FILE)[name]
    with open(f"{OUT}/exp34_{kind}.pkl", "rb") as f:
        models = pickle.load(f)
    if mode == "1hz":
        d = I.simulate_1hz_phone_gps(d, seed=idx)
    g = d.copy()
    if (g.gps_lat != 0).all():
        g["true_lat"], g["true_lon"] = g["gps_lat"], g["gps_lon"]
    models = practice.PracticeModels(models, d["gps_speed"].values[::I.HZ].astype(float), I.road_track(name, g))
    rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), N_STARTS)
    r = pd.DataFrame(rows)
    r["mode"] = mode
    return r


def full(kind, workers=5):
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    jobs = [(n, m, order.index(n), kind) for n in names for m in ("1hz", "phone")]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        r = pd.concat(list(pool.map(job, jobs)), ignore_index=True)
    r.to_csv(f"{OUT}/exp34_full_{kind}.csv", index=False)
    q = r[r.method == "6 FULL+map"]
    f = lambda g: pd.Series(dict(n=len(g), med=g.drift_pct.median(), tot=100 * g.error_m.sum() / g.distance_m.sum(), u10=100 * (g.drift_pct < 10).mean(), metres=g.error_m.median()))
    pd.set_option("display.width", 170)
    print(kind, "full system in", round((time.time() - t0) / 60, 1), "min")
    print(q.groupby(["mode", "tunnel_s"]).apply(f, include_groups=False).round(1).unstack("tunnel_s").to_string(), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sample":
        sample()
    elif cmd == "fit":
        fit(sys.argv[2])
    elif cmd == "full":
        full(sys.argv[2])
