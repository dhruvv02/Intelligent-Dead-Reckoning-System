"""Does a wrong GPS fix with a normal reported accuracy hurt the system? Repeats a teammate's test: 15% of fixes jump 200 m in a random direction, accuracy unchanged.
Validation drives only, dataset phone GPS. Truth is untouched. usage: python3 lab/exp27_gps_outliers.py"""
import os
import pickle
import sys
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
SHARE, JUMP_M = 0.15, 200.0
KEEP = ("2 gyro", "5 FULL", "6 FULL+map")


def corrupt(d, seed):
    """Moves a share of the fixes, and every row that holds that fix until the next one."""
    d = d.copy()
    lat, lon = d.gps_lat.values.copy(), d.gps_lon.values.copy()
    starts = np.flatnonzero((np.diff(lat, prepend=np.nan) != 0) | (np.diff(lon, prepend=np.nan) != 0))
    ends = np.r_[starts[1:], len(d)]
    rng = np.random.default_rng(seed)
    moved = 0
    for a, b in zip(starts, ends):
        if lat[a] != 0 and rng.random() < SHARE:
            angle = rng.uniform(0, 2 * np.pi)
            lat[a:b] += JUMP_M * np.cos(angle) / I.M_PER_DEG
            lon[a:b] += JUMP_M * np.sin(angle) / (I.M_PER_DEG * np.cos(np.radians(lat[a])))
            moved += 1
    d["gps_lat"], d["gps_lon"] = lat, lon
    return d, moved, len(starts)


def job(a):
    name, idx, kind = a
    engine_v11.install()
    engine_v11.install_gravity_yaw()
    engine_v11.install_own_stop()
    engine_v11.install_good_anchor()
    engine_v11.install_carry_forward()
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in KEEP}
    d = pd.read_pickle(config.DRIVES_FILE)[name]
    with open(config.OUT / "trees_final.pkl", "rb") as f:
        models = pickle.load(f)
    if kind == "jumps":
        d, moved, total = corrupt(d, idx)
        print(name, moved, "of", total, "fixes moved", flush=True)
    rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), N_STARTS)
    r = pd.DataFrame(rows)
    r["kind"] = kind
    return r


if __name__ == "__main__":
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    jobs = [(n, order.index(n), k) for n in names for k in ("clean", "jumps")]
    with ProcessPoolExecutor(8) as pool:
        r = pd.concat(list(pool.map(job, jobs)), ignore_index=True)
    r.to_csv(f"{common.HERE}/out/exp27_gps_outliers.csv", index=False)
    r = r[r.tunnel_s == 60]
    g = r.groupby(["method", "kind"])
    print(pd.DataFrame(dict(n=g.size(), median_pct=g.drift_pct.median(), total_pct=g.error_m.sum() / g.distance_m.sum() * 100, under10=g.drift_pct.apply(lambda x: (x < 10).mean() * 100), median_m=g.error_m.median(), p95_m=g.error_m.quantile(.95))).round(1))
