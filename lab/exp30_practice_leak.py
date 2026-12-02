"""Practice outages read road features along the track before the outage. As built they take the heading from truth, and the whole true track if any GPS row is 0. A live phone has neither.
This compares that with a causal version: GPS course as heading and GPS position always, held across missing fixes. Paired outages. Validation drives and the six-phone sample. usage (from idr_advanced): python3 lab/exp30_practice_leak.py"""
import os
import pickle
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
os.environ["NAV_DRIVES"] = str(HERE / "out" / "nav_sample")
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
import test_sixphone_nav as nav

N_STARTS = 15
KEEP = ("2 gyro", "5 FULL", "6 FULL+map")
PLAIN_ROAD_TRACK = I.road_track
V16 = dict(V11=True, OWNSTOP=True, ANCHOR=True, TYRE=True, PRACTICE=True, PRACTICE_KEEP_CHECK=True, CARRY=True, OWN=True, MODELS="out/trees_final_without_{car}.pkl")


def causal_road_track(name, drive):
    g = drive.copy()
    g["true_lat"] = g["gps_lat"].where(g["gps_lat"] != 0).ffill().bfill()
    g["true_lon"] = g["gps_lon"].where(g["gps_lon"] != 0).ffill().bfill()
    g["true_heading"] = g["gps_course"]
    return PLAIN_ROAD_TRACK(name, g)


def io_job(a):
    name, mode, idx, kind = a
    engine_v11.install()
    engine_v11.install_gravity_yaw()
    engine_v11.install_own_stop()
    engine_v11.install_good_anchor()
    engine_v11.install_carry_forward()
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in KEEP}
    I.road_track = causal_road_track if kind == "causal" else PLAIN_ROAD_TRACK
    d = pd.read_pickle(config.DRIVES_FILE)[name]
    with open(config.OUT / "trees_final.pkl", "rb") as f:
        models = pickle.load(f)
    if mode == "1hz":
        d = I.simulate_1hz_phone_gps(d, seed=idx)
    g = d.copy()
    if (g.gps_lat != 0).all():
        g["true_lat"], g["true_lon"] = g["gps_lat"], g["gps_lon"]
    models = practice.PracticeModels(models, d["gps_speed"].values[::I.HZ].astype(float), I.road_track(name, g))
    rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), N_STARTS)
    r = pd.DataFrame(rows)
    r["mode"], r["kind"] = mode, kind
    return r


def six_job(a):
    path, kind = a
    I.road_track = causal_road_track if kind == "causal" else PLAIN_ROAD_TRACK
    d = pd.read_pickle(path)
    zero = int((d.gps_lat == 0).sum())
    rows = nav.job((path, V16))
    r = pd.DataFrame(rows)
    r["kind"], r["zero_rows"] = kind, zero
    return r


def table(r, keys):
    g = r.groupby(keys)
    return pd.DataFrame(dict(n=g.size(), median=g.drift_pct.median(), total=g.error_m.sum() / g.distance_m.sum() * 100, under10=g.drift_pct.apply(lambda v: (v < 10).mean() * 100))).round(2)


if __name__ == "__main__":
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    paths = sorted(str(p) for p in (HERE / "out" / "nav_sample").glob("*.pkl") if not p.name.startswith("._"))
    with ProcessPoolExecutor(5) as pool:
        io = pd.concat(list(pool.map(io_job, [(n, m, order.index(n), k) for n in names for m in ("1hz", "phone") for k in ("as_built", "causal")])), ignore_index=True)
        six = pd.concat(list(pool.map(six_job, [(p, k) for p in paths for k in ("as_built", "causal")])), ignore_index=True)
    io.to_csv(HERE / "out" / "exp30_io.csv", index=False)
    six.to_csv(HERE / "out" / "exp30_six.csv", index=False)
    pd.set_option("display.width", 170)
    print("zero GPS rows, six-phone recordings with any:", six[six.zero_rows > 0][["drive", "phone", "zero_rows"]].drop_duplicates().to_string(index=False))
    for label, r, extra in (("IO validation", io, ["mode"]), ("six-phone sample", six, [])):
        q = r[r.method == "6 FULL+map"]
        print(label); print(table(q, extra + ["tunnel_s", "kind"]).to_string())
        key = [c for c in ("drive", "phone", "mode", "start", "tunnel_s") if c in q.columns]
        p = q[q.kind == "as_built"].merge(q[q.kind == "causal"], on=key, suffixes=("_a", "_c"))
        same = (p.error_m_a - p.error_m_c).abs() < 0.05
        print("paired", len(p), "unchanged share", round(float(same.mean()), 3), "mean change m (causal - as built)", round(float((p.error_m_c - p.error_m_a).mean()), 2))
