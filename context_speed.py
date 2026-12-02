"""Speed trees that also know how the car was driving before the outage.

The trees alone pull speeds towards the average: they guess a slowdown when cruising fast and a speed-up when crawling.
A summary of GPS speed over the last two minutes before the anchor gives them the traffic situation.
Only GPS from before the outage is used. The self-check keeps using the plain trees.

REJECTED on 3 Nov 2026. Speed alone improved (60 s total 7.65 to 7.41 %), but full navigation did not: comma chunk 3 at 60 s
went from 7.1 to 7.4 % total and six-phone stayed the same. Kept because test_context_trees.py uses history().
"""
import numpy as np
import pandas as pd

import config  # noqa: F401  sets the import path
import idr_all_in_one_new as legacy


def history(gps_speed_per_second):
    """For each second, from GPS speed up to and including it: means, range, spread, share stopped, trend."""
    s = pd.Series(np.asarray(gps_speed_per_second, float))
    r120, r60, r30 = s.rolling(120, min_periods=5), s.rolling(60, min_periods=5), s.rolling(30, min_periods=5)
    stopped = (s < 1.0).astype(float).rolling(120, min_periods=5).mean()
    return np.c_[r30.mean(), r120.mean(), r120.max(), r120.min(), r60.std(), stopped, s - s.shift(30), s - s.shift(120)].astype(np.float32)


def fit(models, X, y, names, roads, drives, per_second=2, seed=0):
    """Adds the context trees to trained SpeedModels: without road features, and with them."""
    rng = np.random.default_rng(seed)
    plain, with_road, targets = [], [], []
    for name in np.unique(names):
        idx = np.where(names == name)[0]
        if len(idx) < legacy.ANCHOR_MAX_S + 20:
            continue
        F, v = X[models.columns].values[idx].astype(np.float32), y[idx]
        H = history(drives[name]["gps_speed"].values[::legacy.HZ])[:len(idx)]
        t = np.repeat(np.arange(legacy.ANCHOR_MAX_S + 10, len(idx)), per_second)
        a = t - rng.integers(1, legacy.ANCHOR_MAX_S + 1, len(t))
        rows = legacy.anchored_rows(F, v, t, a)
        plain.append(np.c_[rows, H[a]])
        with_road.append(np.c_[rows, roads[name][t], roads[name][a], H[a]])
        targets.append(v[t] - v[a])
    targets = np.concatenate(targets)
    models.anchored_ctx = legacy.new_regressor(14).fit(np.vstack(plain), targets)
    models.road_ctx = legacy.new_regressor(16).fit(np.vstack(with_road), targets)
    return models
