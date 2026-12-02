"""Validation drives: the same outages with no route, a correct route, and a wrong route the car leaves."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import pickle
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as legacy
import route_prior

DRIVES = ["M", "S2", "Vta30", "Vw3", "Vw16a", "Y1"]
OUT_S = 120


def job(a):
    name, mode = a
    route_prior.install()
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in legacy.STATIONARY_DRIVES)
    d = legacy.simulate_1hz_phone_gps(drives[name], seed=order.index(name)) if mode == "1hz" else drives[name]
    with open(config.HGB_BASELINE_FILE, "rb") as f:
        models = pickle.load(f)
    fixes = legacy.gps_fix_rows(d)
    starts = legacy.pick_tunnel_starts(d, fixes, np.random.default_rng(1000 + DRIVES.index(name)), 30)
    last = [int(fixes[fixes <= s][-1]) for s in starts]
    run = legacy.DriveRun(d, models, legacy.FilterSettings(), save_at=sorted(set(starts) | set(last)), road_name=name)
    if run.road is None:
        return []
    G = nx.read_graphml(legacy.MAP_DIR / f"{name}.graphml", force_multigraph=True)
    tx, ty = run.frame.to_xy(d.true_lat.values, d.true_lon.values)
    v, rows = d.true_speed.values, []
    n = OUT_S * legacy.HZ
    for s in starts:
        before, end = max(s - 600, 0), min(s + n + 300, len(tx))
        right = (tx[before:end:5], ty[before:end:5])
        other = legacy.wrong_route(G, run.frame, tx[s:s + n:10], ty[s:s + n:10])
        wrong = (np.r_[tx[before:s:5], other[0]], np.r_[ty[before:s:5], other[1]]) if other is not None else None
        for case, route in (("no route", None), ("follows route", right), ("leaves route", wrong)):
            if case == "leaves route" and route is None:
                continue
            route_prior.set_route(run.road, *(route if route is not None else (None, None)))
            x, y = run.tunnel(s, n, legacy.METHODS[legacy.BEST])
            for sec in (60, 120):
                e = sec * legacy.HZ - 1
                rows.append(dict(drive=name, mode=mode, case=case, start=s, sec=sec, has_wrong=wrong is not None, err=float(np.hypot(x[e] - tx[s + e], y[e] - ty[s + e])), dist=float(v[s:s + e + 1].sum() / legacy.HZ)))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        rows = sum(ex.map(job, [(n, m) for n in DRIVES for m in ("1hz", "phone")]), [])
    r = pd.DataFrame(rows)
    r = r[r.dist > 20]
    r["d"] = 100 * r.err / r.dist
    r.to_csv(config.OUT / "route_prior.csv", index=False)
    t = r.groupby(["mode", "sec", "case"], sort=False).apply(lambda q: pd.Series(dict(n=len(q), median=q.d.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.d < 10).mean())), include_groups=False).round(1)
    print(t.to_string())
    s = r[r.has_wrong].groupby(["mode", "sec", "case"], sort=False).apply(lambda q: pd.Series(dict(n=len(q), median=q.d.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.d < 10).mean())), include_groups=False).round(1)
    print("\nonly outages where a wrong route exists, so all three cases cover the same outages:")
    print(s.to_string())
