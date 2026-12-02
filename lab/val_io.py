"""IO-VNBD validation drives, simulated 1 Hz and dataset sparse GPS, with trees that exclude them. usage: python3 lab/val_io.py LABEL [carry] [practice]"""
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
import practice

N_STARTS = 30
KEEP = ("2 gyro", "5 FULL", "6 FULL+map")


def job(a):
    name, mode, idx, flags = a
    engine_v11.install()
    engine_v11.install_gravity_yaw()
    engine_v11.install_own_stop()
    engine_v11.install_good_anchor()
    if "carry" in flags:
        engine_v11.install_carry_forward()
    if "stopbias" in flags:
        engine_v11.STOP_BIAS_MIN_ROWS, engine_v11.STOP_BIAS_MAX_AGE_S = 100, 180
        engine_v11.install_stop_bias()
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in KEEP}
    d = pd.read_pickle(config.DRIVES_FILE)[name]
    with open(config.OUT / "trees_final.pkl", "rb") as f:
        models = pickle.load(f)
    if mode == "1hz":
        d = I.simulate_1hz_phone_gps(d, seed=idx)
    if "practice" in flags:
        g = d.copy()
        if (g.gps_lat != 0).all():
            g["true_lat"], g["true_lon"] = g["gps_lat"], g["gps_lon"]
        models = practice.PracticeModels(models, d["gps_speed"].values[::I.HZ].astype(float), I.road_track(name, g))
    rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), N_STARTS)
    r = pd.DataFrame(rows)
    r["mode"] = mode
    return r


if __name__ == "__main__":
    label, flags = sys.argv[1], sys.argv[2:]
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    jobs = [(n, m, order.index(n), flags) for n in names for m in ("1hz", "phone")]
    with ProcessPoolExecutor(8) as pool:
        r = pd.concat(list(pool.map(job, jobs)), ignore_index=True)
    r.to_csv(f"{common.HERE}/out/val_{label}.csv", index=False)
    q = r[r.method == "6 FULL+map"]
    f = lambda g: pd.Series(dict(n=len(g), med=g.drift_pct.median(), tot=100 * g.error_m.sum() / g.distance_m.sum(), u10=100 * (g.drift_pct < 10).mean(), metres=g.error_m.median()))
    pd.set_option("display.width", 170)
    print(label, flags)
    print(q.groupby(["mode", "tunnel_s"]).apply(f, include_groups=False).round(1).unstack("tunnel_s").to_string())
