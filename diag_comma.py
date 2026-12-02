"""Why does the system lose accuracy on comma2k19? For each outage: error along and across the road, distance from the
filter against truth, start speed error, the speed source chosen, gyro state, and the same outage with perfect speed or heading.
Analysis only: nothing here changes the system. Using this on a chunk means that chunk no longer counts as a blind test.

usage: python3 diag_comma.py LABEL   (with NAV_DRIVES and NAV_MAPS set as for test_sixphone_nav.py)
"""
import glob
import os
import pickle
import sys
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as legacy
import test_sixphone_nav as nav

OVER = dict(V11=True, OWNSTOP=True, ANCHOR=True)
MODEL = os.environ.get("DIAG_MODELS", "out/trees_all_data.pkl")
LENGTHS = (30, 60, 120)


def job(path):
    nav.setup(OVER)
    key = os.path.basename(path)[:-4]
    recording = key.rsplit("__", 1)[0]
    d = pd.read_pickle(path)
    with open(MODEL, "rb") as f:
        models = pickle.load(f)
    if os.environ.get("DIAG_TYRE"):
        import tyre
        tyre.install_self_check_override(legacy)
        models = tyre.TyreModels(models, tyre.TyreTracker(nav.vibration(key), d["gps_speed"].values[::legacy.HZ].astype(float)))
    fixes = legacy.gps_fix_rows(d)
    starts = legacy.pick_tunnel_starts(d, fixes, np.random.default_rng(sum(map(ord, key))), nav.PER_DRIVE)
    if not starts:
        return []
    last = [int(fixes[fixes <= s][-1]) for s in starts]
    run = legacy.DriveRun(d, models, legacy.FilterSettings(), save_at=sorted(set(starts) | set(last)), road_name=recording)
    tx, ty = run.frame.to_xy(d.true_lat.values, d.true_lon.values)
    v, h = d.true_speed.values, np.radians(d.true_heading.values)
    method = legacy.METHODS[legacy.BEST]
    plain_step = legacy.DriveRun.step
    rows = []
    for scenario in ("system", "speed", "heading", "both"):
        def step(self, f, g, c, i, *a, **k):
            plain_step(self, f, g, c, i, *a, **k)
            if k.get("in_outage"):
                if scenario in ("speed", "both"):
                    f.s[3], f.P[3, 3] = v[i], 0.01
                if scenario in ("heading", "both"):
                    f.s[2], f.P[2, 2] = legacy.wrap(h[i]), 1e-4
        legacy.DriveRun.step = step
        for s in starts:
            x, y = run.tunnel(s, 1200, method)
            trail = run.outage_trail
            f0 = run.outage_start(s)
            source, trust = run.speed_choice(f0, seed=f0)
            speed = np.array([t[4][3] for t in trail])
            heading = np.array([t[4][2] for t in trail])
            first = trail[0][0]
            for L in LENGTHS:
                e = L * 10 - 1
                part = np.arange(s, s + e + 1)
                dist = v[part].sum() / 10
                if dist < 20:
                    continue
                ex, ey = x[e] - tx[s + e], y[e] - ty[s + e]
                direction = np.arctan2(tx[s + e] - tx[s], ty[s + e] - ty[s]) if dist > 0 else 0.0   # x east, y north
                along = ex * np.sin(direction) + ey * np.cos(direction)
                across = ex * np.cos(direction) - ey * np.sin(direction)
                idx = part - first
                idx = idx[(idx >= 0) & (idx < len(speed))]
                row = dict(rec=recording[-20:], scenario=scenario, s=s, L=L, dist=dist, err=float(np.hypot(ex, ey)), along=float(along), across=float(across),
                           filter_dist=float(speed[idx].sum() / 10), heading_err=float(np.degrees(np.abs(np.arctan2(np.sin(heading[idx] - h[part[-len(idx):]]), np.cos(heading[idx] - h[part[-len(idx):]]))).mean())),
                           v0_err=float(d["gps_speed"].values[f0] - v[f0]), v0=float(v[f0]), source=source, trust=float(trust), gyro_ok=bool(run.saved[f0][1].ok),
                           stop_ok=bool(engine_v11.stop_detector_ok(run, f0, method.stop_probability)), p_stop=float(np.mean(run.ai["p_stop"][s // 10:(s + e) // 10 + 1] > method.stop_probability)),
                           true_stop=float(np.mean(v[part] < 0.5)), anchor_lag=(s - f0) / 10, speed_sd=float(v[part].std()))
                rows.append(row)
    legacy.DriveRun.step = plain_step
    return rows


def main():
    label = sys.argv[1]
    paths = sorted(p for p in glob.glob(f"{nav.DRIVES}/*.pkl") if not os.path.basename(p).startswith("._"))
    with ProcessPoolExecutor(6) as pool:
        r = pd.DataFrame(sum(pool.map(job, paths), []))
    r["pct"] = 100 * r.err / r.dist
    r.to_csv(config.OUT / f"diag_{label}.csv", index=False)
    pd.set_option("display.width", 180)
    print("what would perfect speed or heading give:")
    print(r.groupby(["scenario", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(1).unstack("L").to_string())
    q = r[(r.scenario == "system") & (r.L == 60)].copy()
    q["dist_ratio"] = q.filter_dist / q.dist
    print("\nsystem, 60 s: distance from filter / true, signed along and across error (m):")
    print(q[["dist_ratio", "along", "across", "heading_err", "v0_err", "p_stop", "true_stop", "anchor_lag", "speed_sd"]].describe().loc[["mean", "25%", "50%", "75%"]].round(2).to_string())
    print("\nby speed source, gyro state, stop check:")
    for c in ("source", "gyro_ok", "stop_ok"):
        print(q.groupby(c).apply(lambda g: pd.Series(dict(n=len(g), median=g.pct.median(), total=100 * g.err.sum() / g.dist.sum(), under10=100 * (g.pct < 10).mean(), ratio=g.dist_ratio.median(), heading=g.heading_err.median(), p_stop=g.p_stop.mean())), include_groups=False).round(2).to_string())
    print("\nby drive:")
    print(q.groupby("rec").apply(lambda g: pd.Series(dict(total=100 * g.err.sum() / g.dist.sum(), ratio=g.dist_ratio.median(), heading=g.heading_err.median(), v0_err=g.v0_err.median(), p_stop=g.p_stop.mean(), stops=g.true_stop.mean(), gyro_ok=g.gyro_ok.mean(), stop_ok=g.stop_ok.mean(), hold=(g.source == "hold").mean())), include_groups=False).round(2).sort_values("total").to_string())


if __name__ == "__main__":
    main()
