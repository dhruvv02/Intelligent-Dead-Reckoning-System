"""The heading choices from the first real rides, on data with exact truth: does turning about gravity, with the compass off during outages, help or hurt on Android phones in cars?
Python engine, phone version (no wheel tracker or own-car learning), paired outages. usage: python3 lab/exp33_phone_heading.py"""
import copy
import glob
import os
import pickle
import sys
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("NAV_PER_DRIVE", "10")
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as legacy
import practice
import test_sixphone_nav as nav

ANDROID = ("Galaxy_S10", "Galaxy_Z_Fold5", "Mi_11", "Mi_15")
HZ = legacy.HZ


def gravity_cal(run, row, base):
    acc = run.d[["ax", "ay", "az"]].values[max(row - 30 * HZ, 0):row + 1]
    up = np.nanmean(acc, axis=0)
    size = np.linalg.norm(up)
    if not np.isfinite(size) or abs(size - 9.8) > 1.5:
        return base
    g = legacy.GyroCalibration(-up / size)
    g.ok = True
    speed, course = run.d["gps_speed"].values, np.radians(run.d["gps_course"].values)
    f = run.fixes[(run.fixes < row) & (run.fixes >= row - 600 * HZ)]
    f = f[np.r_[True, np.diff(f // (3 * HZ)) > 0]] if len(f) else f
    if len(f) > 1:
        a, b = f[:-1], f[1:]
        keep = (speed[a] > 4) & (speed[b] > 4) & ((b - a) <= 15 * HZ)
        a, b = a[keep], b[keep]
        if len(a):
            change = np.array([legacy.wrap(course[j] - course[i]) for i, j in zip(a, b)])
            yaw = ((run.gyro_cum[b] - run.gyro_cum[a]) / HZ) @ g.k
            g.bias = engine_v11.gyro_bias_from_gps((change - yaw) / ((b - a) / HZ))
    return g


def gyro_gap(run, row, g, history_s=180):
    """Median gap between this gyro's turns and recent GPS turns, in deg/s, or None with too few pairs."""
    speed, course = run.d["gps_speed"].values, np.radians(run.d["gps_course"].values)
    f = run.fixes[(run.fixes < row) & (run.fixes >= row - history_s * HZ)]
    f = f[np.r_[True, np.diff(f // (3 * HZ)) > 0]] if len(f) else f
    if len(f) < 2:
        return None
    a, b = f[:-1], f[1:]
    keep = (speed[a] > 4) & (speed[b] > 4) & ((b - a) <= 15 * HZ)
    a, b = a[keep], b[keep]
    if len(a) < 5:
        return None
    seconds = (b - a) / HZ
    change = np.array([legacy.wrap(course[j] - course[i]) for i, j in zip(a, b)])
    yaw = ((run.gyro_cum[b] - run.gyro_cum[a]) / HZ) @ g.k + g.bias * seconds
    return float(np.degrees(np.median(np.abs(legacy.wrap(change - yaw)) / seconds)))


def job(a):
    path, kind = a
    nav.setup(dict(V11=True, ANCHOR=True, CARRY=True))
    key = os.path.basename(path)[:-4]
    car, env, rec, phone = key.split("__")
    recording = f"{car}__{env}__{rec}"
    d = pd.read_pickle(path)
    with open(config.OUT / f"trees_final_without_{car}.pkl", "rb") as f:
        models = pickle.load(f)
    models = practice.PracticeModels(models, d["gps_speed"].values[::HZ].astype(float), None)
    legacy.METHODS = {m: c for m, c in legacy.METHODS.items() if m in ("2 gyro", "5 FULL", "6 FULL+map")}
    if kind != "base":
        plain = legacy.DriveRun.tunnel

        def tunnel(self, start, n_rows, settings=None):
            f0 = self.outage_start(start)
            f, g, c = self.saved[f0]
            cal = gravity_cal(self, f0, g)
            self.saved[f0] = (f, cal, c)
            cfg = copy.copy(settings if settings is not None else self.cfg)
            if kind == "gravity_nocompass":
                cfg.use_compass = False
            if kind.startswith("trusted_"):
                gap = gyro_gap(self, f0, cal)
                if gap is not None and gap < float(kind.split("_")[1]):
                    cfg.use_compass = False
            try:
                return plain(self, start, n_rows, cfg)
            finally:
                self.saved[f0] = (f, g, c)
        legacy.DriveRun.tunnel = tunnel
    rows, _ = legacy.test_drive(recording, d, models, np.random.default_rng(sum(map(ord, key))), int(os.environ["NAV_PER_DRIVE"]))
    ok = np.r_[0, np.cumsum(d.truth_ok.values.astype(int))]
    return [{**r, "phone": phone, "env": env, "car": car, "kind": kind} for r in rows if ok[min(int(r["start"]) + int(r["tunnel_s"]) * HZ, len(d))] - ok[int(r["start"])] == int(r["tunnel_s"]) * HZ]


if __name__ == "__main__":
    paths = [p for p in sorted(glob.glob("/Volumes/T7/idr_data/drives10hz/[!.]*.pkl")) if os.path.basename(p)[:-4].split("__")[3] in ANDROID]
    print(len(paths), "Android recordings", flush=True)
    with ProcessPoolExecutor(6) as pool:
        r = pd.DataFrame(sum(pool.map(job, [(p, k) for k in ("base", "gravity", "trusted_1", "trusted_2", "trusted_3") for p in paths], chunksize=1), []))
    r.to_csv(f"{HERE}/out/exp33_phone_heading.csv", index=False)
    f = lambda g: pd.Series(dict(n=len(g), median=g.drift_pct.median(), total=100 * g.error_m.sum() / g.distance_m.sum(), under10=100 * (g.drift_pct < 10).mean(), metres=g.error_m.median(), p90=g.drift_pct.quantile(.9)))
    q = r[r.method.isin(["5 FULL", "6 FULL+map"])]
    print(q.groupby(["method", "tunnel_s", "kind"]).apply(f, include_groups=False).round(1).to_string())
    print(q[(q.method == "6 FULL+map") & (q.tunnel_s == 60)].groupby(["env", "kind"]).apply(f, include_groups=False).round(1).to_string())
    print(q[(q.method == "6 FULL+map") & (q.tunnel_s == 60)].groupby(["phone", "kind"]).apply(f, include_groups=False).round(1).to_string())
