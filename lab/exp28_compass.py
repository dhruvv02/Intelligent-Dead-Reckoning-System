"""What the compass is worth, and what a disturbed one costs. Normal against no compass at all, and against steel-like disturbance: a strong field offset for 60 s in every 180 s, which also falls inside many outages.
Validation drives only, dataset phone GPS. usage: python3 lab/exp28_compass.py"""
import os
import pickle
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as I

N_STARTS = 15
KEEP = ("2 gyro", "5 FULL", "6 FULL+map")
OFFSET_UT = 40.0


def job(a):
    name, idx, kind = a
    engine_v11.install(compass=kind != "off")
    engine_v11.install_gravity_yaw()
    engine_v11.install_own_stop()
    engine_v11.install_good_anchor()
    engine_v11.install_carry_forward()
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in KEEP}
    d = pd.read_pickle(config.DRIVES_FILE)[name].copy()
    with open(config.OUT / "trees_final.pkl", "rb") as f:
        models = pickle.load(f)
    mag = [c for c in ("mx", "my", "mz", "mag_x", "mag_y", "mag_z") if c in d.columns]
    if kind == "off":
        for c in mag:
            d[c] = np.nan
    if kind == "steel":
        rng = np.random.default_rng(idx)
        block = (np.arange(len(d)) // (60 * I.HZ)) % 3 == 1
        for c in mag:
            d.loc[block, c] = d[c].values[block] + OFFSET_UT * rng.choice([-1, 1])
    rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), N_STARTS)
    r = pd.DataFrame(rows)
    r["kind"] = kind
    return r


if __name__ == "__main__":
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    print("magnet columns:", [c for c in drives[names[0]].columns if c.lower().startswith("m")], flush=True)
    del drives
    jobs = [(n, order.index(n), k) for n in names for k in ("normal", "off", "steel")]
    with ProcessPoolExecutor(4) as pool:
        r = pd.concat(list(pool.map(job, jobs)), ignore_index=True)
    r.to_csv(f"{common.HERE}/out/exp28_compass.csv", index=False)
    for T in (60, 120):
        x = r[r.tunnel_s == T]
        g = x.groupby(["method", "kind"])
        print(T, "s\n", pd.DataFrame(dict(n=g.size(), median_pct=g.drift_pct.median(), total_pct=g.error_m.sum() / g.distance_m.sum() * 100, under10=g.drift_pct.apply(lambda v: (v < 10).mean() * 100))).round(1))
