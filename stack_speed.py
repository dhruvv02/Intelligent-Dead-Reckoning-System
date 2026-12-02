"""Stacking: a small boosted model learns when to trust the trees, the road-aware trees, the deep models and held speed.
It trains on predictions for drives those models never saw (stacking folds), then is judged on the validation drives.
Run after: train_speed.py --no-road --leave-out K --name stack --seed K  for K = 0, 1, 2."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

import config
import data as dataset
import idr_all_in_one_new as legacy
from speed_net import SpeedNet, make_inputs

L = config.OUTAGE_S


def nets_from(tags):
    out = []
    for tag in tags:
        c = torch.load(config.OUT / f"{tag}.pt", weights_only=False)
        net = SpeedNet(c["n_inputs"], c["hidden"])
        net.load_state_dict(c["state"])
        out.append((net.eval(), c["scaler"]))
    return out


def base_rows(d, s, trees, nets):
    """One row per second of the outage: every base model's speed, plus context."""
    v0, F, road = float(d["v"][s]), d["F"], d["road"]
    plain = trees.predict_anchored(F, s, v0, L)[0]
    with_road = np.array([trees.predict_road_speed(F, s, t, v0, road[t], road[s]) for t in range(s + 1, s + L + 1)])
    none = np.full_like(road, np.nan)
    deep = []
    with torch.no_grad():
        for net, scaler in nets:
            deep.append(np.clip(v0 + net(torch.from_numpy(make_inputs(F, none, s, L, v0, scaler))[None])[0][0].numpy(), 0, None))
    deep = np.mean(deep, 0)
    secs = np.arange(1, L + 1)
    return np.c_[plain, with_road, deep, np.full(L, v0), secs, road[s + 1:s + L + 1, :2], with_road - deep, plain - deep, np.cumsum(with_road) / secs, np.cumsum(deep) / secs]


def main():
    drives, columns = dataset.load_dataset()
    folds = dataset.stack_folds(drives)
    rng = np.random.default_rng(5)
    roads = {n: drives[n]["road"] for n in drives}
    X, y, groups = [], [], []
    train_all = [n for f in folds for n in f]
    for k, held in enumerate(folds):
        names = [n for n in train_all if n not in held]
        table = pd.DataFrame(np.vstack([drives[n]["F"] for n in names]), columns=columns)
        speed = np.concatenate([drives[n]["v"] for n in names])
        row_names = np.concatenate([[n] * len(drives[n]["v"]) for n in names])
        trees = legacy.SpeedModels().fit(table, speed, row_names, {n: roads[n] for n in names})
        nets = nets_from([f"stack_noroad_{k}"])
        for n in held:
            d = drives[n]
            for s in rng.choice(dataset.start_candidates(d), min(40, len(dataset.start_candidates(d))), replace=False):
                X.append(base_rows(d, int(s), trees, nets))
                y.append(d["v"][s + 1:s + L + 1])
                groups.append(n)
        print(f"fold {k} done, {len(held)} held drives, {len(X)} outages", flush=True)
    X, y = np.vstack(X), np.concatenate(y)
    target = y - 0.5 * (X[:, 1] + X[:, 2])                    # boost on what the two best base models still miss
    meta = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=5.0, random_state=0).fit(X, target)
    with open(config.OUT / "stack_meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    with open(config.HGB_BASELINE_FILE, "rb") as f:
        final_trees = pickle.load(f)
    nets = nets_from(["gru_noroad_0", "gru_noroad_1", "gru_noroad_2"])
    rng, rows = np.random.default_rng(7), []
    for name in dataset.split_names(drives)[2]:
        d = drives[name]
        if len(dataset.start_candidates(d)) < 30:
            continue
        for s in rng.choice(dataset.start_candidates(d), 30, replace=False):
            s = int(s)
            B = base_rows(d, s, final_trees, nets)
            true = d["v"][s + 1:s + L + 1]
            stack = np.clip(0.5 * (B[:, 1] + B[:, 2]) + meta.predict(B), 0, None)
            for method, g in (("trees + road", B[:, 1]), ("deep (no road)", B[:, 2]), ("average", 0.5 * (B[:, 1] + B[:, 2])), ("stacked boosting", stack)):
                for sec in (30, 60, 120):
                    rows.append(dict(method=method, L=sec, dist=true[:sec].sum(), err=abs(g[:sec].sum() - true[:sec].sum())))
    r = pd.DataFrame(rows)
    r = r[r.dist > 20]
    r["pct"] = 100 * r.err / r.dist
    print(r.groupby(["method", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(2).unstack("L").to_string())


if __name__ == "__main__":
    main()
