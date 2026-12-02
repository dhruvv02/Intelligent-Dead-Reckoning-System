"""Outages soon after a drive begins, before the gyro has seen enough turns. Should gravity replace the typical phone's axes?
Six-phone drives and IO-VNBD validation drives only. usage: python3 test_early_start.py"""
import glob
import os
import pickle
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as legacy

LENGTH_S = 120
AFTER_START = (90, 120, 150, 180, 240)


def job(a):
    path, name, map_dir, truth_col, gravity = a
    legacy.MAP_DIR = Path(map_dir)
    engine_v11.install()
    if gravity:
        engine_v11.install_gravity_yaw()
    drive = pd.read_pickle(path)
    d = drive[name] if isinstance(drive, dict) else drive
    label = name if isinstance(drive, dict) else os.path.basename(path)[:-4]
    road = label if isinstance(drive, dict) else "__".join(label.split("__")[:3])
    if "truth_ok" not in d:
        d = legacy.simulate_1hz_phone_gps(d, seed=1)
    with open(config.OUT / ("trees_all_data.pkl"), "rb") as f:
        models = pickle.load(f)
    fixes = legacy.gps_fix_rows(d)
    v = d.true_speed.values
    good = [s * legacy.HZ for s in AFTER_START if (s + LENGTH_S) * legacy.HZ < len(d) and v[s * legacy.HZ] > 3]
    if not good:
        return []
    good = [int(fixes[fixes <= s][-1]) for s in good]
    run = legacy.DriveRun(d, models, legacy.FilterSettings(), save_at=sorted(set(good)), road_name=road)
    tx, ty = run.frame.to_xy(d.true_lat.values, d.true_lon.values)
    rows = []
    for s in good:
        n = LENGTH_S * legacy.HZ
        dist = v[s:s + n].sum() / legacy.HZ
        if dist < 100 or ("truth_ok" in d and not d.truth_ok.values[s:s + n].all()):
            continue
        for m in ("2 gyro", legacy.BEST):
            x, y = run.tunnel(s, n, legacy.METHODS[m])
            rows.append(dict(drive=label, kind="io" if isinstance(drive, dict) else "six", gravity=gravity, method=m, after_s=s // 10, err=float(np.hypot(x[-1] - tx[s + n - 1], y[-1] - ty[s + n - 1])), dist=dist, ok=run.saved[s][1].ok))
    return rows


if __name__ == "__main__":
    six = [(p, os.path.basename(p), "/Volumes/T7/idr_data/maps", None) for p in sorted(glob.glob("/Volumes/T7/idr_data/drives10hz/[!.]*.pkl"))]
    io = [(str(config.DRIVES_FILE), n, str(legacy.MAP_DIR), None) for n in legacy.VALIDATION_DRIVES]
    rows = []
    for g in (False, True):                                # separate workers, because the gravity option cannot be undone
        with ProcessPoolExecutor(6) as pool:
            rows += sum(pool.map(job, [(*j, g) for j in six + io]), [])
    r = pd.DataFrame(rows)
    r["pct"] = 100 * r.err / r.dist
    r.to_csv(config.OUT / "early_start.csv", index=False)
    pd.set_option("display.width", 150)
    print(r.groupby(["kind", "method", "gravity"]).apply(lambda q: pd.Series(dict(n=len(q), calibrated=100 * q.ok.mean(), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(1).to_string())
    u = r[~r.ok]
    print("\nonly outages where the gyro was not yet calibrated:")
    print(u.groupby(["kind", "method", "gravity"]).apply(lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(1).to_string())
