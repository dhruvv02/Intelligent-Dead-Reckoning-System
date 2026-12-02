"""exp41, speed alone: can the wheel-rotation tracker follow hard speed changes better? Development data only (comma chunks 3-4, never in training).
For outages starting at 15 m/s or more with a calibrated tyre ratio: trees alone (exp36 baseline trees), the tracker as frozen, and variants of
its settings. Distance error over 30/60/120 s from a known speed. usage: python3 lab/exp41_tracker.py"""
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import common
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as I
import idr.wheel as W

VARIANTS = {"frozen": {}, "tree sd 8": dict(SIGMA_TREE=8.0), "tree sd 12": dict(SIGMA_TREE=12.0), "tree sd 20": dict(SIGMA_TREE=20.0),
            "tree sd 8, beta 5": dict(SIGMA_TREE=8.0, BETA=5.0), "tree sd 12, beta 5": dict(SIGMA_TREE=12.0, BETA=5.0),
            "tree sd 8, step 0.5": dict(SIGMA_TREE=8.0, SIGMA_STEP=0.5), "tree sd 8, step 2": dict(SIGMA_TREE=8.0, SIGMA_STEP=2.0), "tree sd 12, step 2": dict(SIGMA_TREE=12.0, SIGMA_STEP=2.0)}


def run(path):
    m = pickle.load(open(common.HERE + "/out/exp36_hgb.pkl", "rb"))
    key = os.path.basename(path)[:-4]
    d = pd.read_pickle(path)
    vert = np.load(f"{config.T7}/comma_vert/{key}.npy")
    F = I.ai_features(d)[m.columns].values
    v = d["true_speed"].values[::I.HZ][:len(F)]
    gps = d["gps_speed"].values[::I.HZ].astype(float)
    sess = d["session"].values[::I.HZ][:len(F)] if "session" in d else np.zeros(len(F))
    trackers = {}
    out = []
    rng = np.random.default_rng(len(key))
    for name, kw in VARIANTS.items():
        bg = kw.get("_BG")
        if bg:
            W.BACKGROUND_S = bg
        T = W.TyreTracker(vert, gps, None)
        W.BACKGROUND_S = 300
        for k, val in kw.items():
            if not k.startswith("_"):
                setattr(T, k, val)
        T.kernel = np.exp(-0.5 * (np.arange(-40, 41) * 0.1 / T.SIGMA_STEP) ** 2)    # the kernel is made in __init__, so remake it
        trackers[name] = T
    starts = [a for a in range(600, len(F) - 121) if v[a] >= 15 and gps[a] >= 15 and sess[a] == sess[a + 120]]
    for a in rng.choice(starts, min(25, len(starts)), replace=False) if starts else []:
        a = int(a)
        if trackers["frozen"].ratio(a) is None:
            continue
        tree, _ = m.predict_anchored(F, a, float(gps[a]), 120)
        t = a + 1 + np.arange(120)
        res = {"trees alone": tree}
        for name, T in trackers.items():
            st = T.start(a, float(gps[a]))
            res[name] = np.array([T.step(st, a + 1 + i, s) for i, s in enumerate(tree)])
        for L in (30, 60, 120):
            for name, p in res.items():
                out.append(dict(drive=key, a=a, L=L, arm=name, err=abs(p[:L].sum() - v[t[:L]].sum()), dist=v[t[:L]].sum(), hard=abs(v[t[L - 1]] - v[a]) > 5))
    return out


if __name__ == "__main__":
    paths = sorted(p for k in (3, 4) for p in glob.glob(f"{config.T7}/comma_drives_c{k}/[!.]*.pkl"))
    with ProcessPoolExecutor(8) as pool:
        rows = sum(pool.map(run, paths), [])
    D = pd.DataFrame(rows); D.to_csv(common.HERE + "/out/exp41_tracker.csv", index=False)
    f = lambda q: 100 * q.err.sum() / q.dist.sum()
    pd.set_option("display.width", 200)
    print("windows per length", D[D.arm == "frozen"].groupby("L").size().to_dict())
    print(pd.concat({"all": D.groupby(["arm", "L"]).apply(f, include_groups=False).unstack("L"), "hard changes": D[D.hard].groupby(["arm", "L"]).apply(f, include_groups=False).unstack("L")}, axis=1).round(2).to_string())
