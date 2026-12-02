"""The live stream must give the same answer as the batch engine. Feeds real six-phone drives sample by sample, hides GPS after a chosen row, and compares positions at 30, 60 and 120 s.
usage: python3 tests/test_stream.py [--full]"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from idr import harness  # noqa: E402
from idr.live import IDRStream  # noqa: E402
from idr.settings import FULL, HZ, MAP, METHODS  # noqa: E402
from idr.system import build  # noqa: E402
from idr.track import gps_fix_rows  # noqa: E402

DRIVE_DIR = f"{config.T7}/drives10hz"
MAP_DIR = Path(config.T7) / "maps"
MODELS = str(config.OUT / "trees_final_without_{car}.pkl")
DRIVES = ("VW_Golf__Urban_Road__recording_1__Mi_11", "VW_Passat__Highway__recording_1__iPhone_8_Plus")
TOLERANCE_M = 1.0
LIMIT_ROWS = 14000


def job(a):
    key, full_stack, method, s = a
    car, env, rec, _ = key.split("__")
    recording = f"{car}__{env}__{rec}"
    d = pd.read_pickle(f"{DRIVE_DIR}/{key}.pkl")
    model = MODELS.replace("{car}", car)
    map_path = MAP_DIR / f"{recording}.graphml"
    vib = harness.vibration(key) if full_stack else None
    fixes = gps_fix_rows(d["gps_lat"].values, d["gps_lon"].values, d["gps_speed"].values, d["gps_course"].values)
    last = int(fixes[fixes <= s][-1])
    run = build(d, model, MAP_DIR, recording, full_stack, vib, None, None, [s, last], practice_road_source="gps")   # the live stream can only use GPS for this
    xs, ys = run.tunnel(s, 120 * HZ, METHODS[method])
    stream = IDRStream(model, map_path if method == MAP else None, practice=full_stack, tyre=full_stack, outage_settings=METHODS[method], sensor_dtype=d.ax.values.dtype, gps_dtype=d.gps_speed.values.dtype)
    stream.seed_override, stream.start_override = s, s
    is_fix = np.zeros(len(d), bool)
    is_fix[fixes] = True
    A, G, M = d[["ax", "ay", "az"]].values, d[["gx", "gy", "gz"]].values, d[["mx", "my", "mz"]].values
    lat, lon, sp, co, ac = (d[c].values for c in ("gps_lat", "gps_lon", "gps_speed", "gps_course", "gps_accuracy"))
    began = time.perf_counter()
    gaps = []
    if method == FULL and full_stack:                      # the batch practice road needs a map whichever method runs
        stream.map_path = map_path
    statuses = set()
    for i in range(s + 120 * HZ):
        fix = (lat[i], lon[i], sp[i], co[i], ac[i]) if is_fix[i] and i <= s else None
        out = stream.push(A[i], G[i], M[i], fix, vib[max(i - 1, 0) * 10:i * 10] if full_stack else None)
        statuses.add(out.status)
        if i >= s and i - s + 1 in (30 * HZ, 60 * HZ, 120 * HZ):
            bx, by = xs[i - s], ys[i - s]
            sx, sy = stream.t.frame.to_xy(out.latitude, out.longitude)
            gaps.append(float(np.hypot(sx - bx, sy - by)))
    seconds = time.perf_counter() - began
    return dict(drive=key[:30], stack="full" if full_stack else "plain", method=method, start=s, gap30=gaps[0], gap60=gaps[1], gap120=gaps[2], realtime=round((s + 120 * HZ) / HZ / seconds, 1), status="/".join(sorted(statuses)))


def gps_comes_back():
    """GPS hidden for 60 s and then returning: the engine goes to dead reckoning, comes back, and gives a corrected path."""
    key = DRIVES[0]
    car, env, rec, _ = key.split("__")
    d = pd.read_pickle(f"{DRIVE_DIR}/{key}.pkl")
    fixes = gps_fix_rows(d["gps_lat"].values, d["gps_lon"].values, d["gps_speed"].values, d["gps_course"].values)
    s = int(harness.pick_starts(d.iloc[:LIMIT_ROWS], fixes[fixes < LIMIT_ROWS], np.random.default_rng(9), 1)[0])
    stream = IDRStream(MODELS.replace("{car}", car), MAP_DIR / f"{car}__{env}__{rec}.graphml", practice=False, tyre=False, sensor_dtype=d.ax.values.dtype, gps_dtype=d.gps_speed.values.dtype)
    is_fix = np.zeros(len(d), bool)
    is_fix[fixes] = True
    A, G, M = d[["ax", "ay", "az"]].values, d[["gx", "gy", "gz"]].values, d[["mx", "my", "mz"]].values
    lat, lon, sp, co, ac = (d[c].values for c in ("gps_lat", "gps_lon", "gps_speed", "gps_course", "gps_accuracy"))
    seen, track, errors = set(), None, []
    for i in range(s + 90 * HZ):
        stream.hide_gps(s < i <= s + 60 * HZ)
        fix = (lat[i], lon[i], sp[i], co[i], ac[i]) if is_fix[i] else None
        out = stream.push(A[i], G[i], M[i], fix)
        seen.add(out.status)
        if out.error_m is not None:
            errors.append(out.error_m)
        track = out.track or track
    good = {"GNSS"} <= seen and ({"DR", "DR+MAP"} & seen) and out.status == "GNSS" and track and len(track) > 400 and errors
    print("GPS hidden and back:", sorted(seen), "corrected path rows", len(track) if track else 0, "live error samples", len(errors), "OK" if good else "FAIL")
    return bool(good)


def main():
    back = gps_comes_back()
    jobs = []
    for key in DRIVES:
        d = pd.read_pickle(f"{DRIVE_DIR}/{key}.pkl")
        fixes = gps_fix_rows(d["gps_lat"].values, d["gps_lon"].values, d["gps_speed"].values, d["gps_course"].values)
        ok = harness.pick_starts(d.iloc[:LIMIT_ROWS], fixes[fixes < LIMIT_ROWS], np.random.default_rng(7), 2)
        jobs += [(key, stack, m, s) for s in ok for stack in (False, True) for m in (FULL, MAP)]
    with ProcessPoolExecutor(3) as pool:
        r = pd.DataFrame(list(pool.map(job, jobs)))
    pd.set_option("display.width", 200)
    print(r.round(3).to_string())
    worst = float(r[["gap30", "gap60", "gap120"]].max().max())
    print(f"largest gap between stream and batch: {worst:.3f} m; real-time factor: {r.realtime.min()}-{r.realtime.max()}")
    print("OK" if worst <= TOLERANCE_M and back else "FAIL")
    return 0 if worst <= TOLERANCE_M and back else 1


if __name__ == "__main__":
    sys.exit(main())
