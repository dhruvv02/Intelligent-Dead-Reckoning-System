"""The simulated-outage test on stored drives: random moments while moving, GPS off for 30, 60 and 120 s, estimate compared with the truth."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .models import load_models  # noqa: F401
from .settings import HZ, METHODS, VEH_MAP
from .system import build

TUNNEL_LENGTHS_S = (30, 60, 120)
T7 = os.environ.get("IDR_DATA", "/Volumes/T7/idr_data")


def vibration(key):
    """100 Hz vertical vibration for this drive, from wherever that dataset keeps it."""
    if key.startswith("comma_"):
        return np.load(f"{T7}/comma_vert/{key}.npy")
    path = f"{T7}/raw100/{key}.npz"
    if os.path.exists(path):
        with np.load(path) as z:
            return z["x"][:, 0]
    return np.load(f"{T7}/other_vert/{key}.npy")


def own_features(path):
    with np.load(path, allow_pickle=False) as z:
        return np.c_[z["F"], pd.DataFrame(z["B"]).dropna(axis=1, how="all").rolling(5, min_periods=1).mean().values, z["B"][:, ~np.isnan(z["B"]).all(0)]]


def pick_starts(d, fixes, rng, n):
    longest = max(TUNNEL_LENGTHS_S) * HZ
    v = d["true_speed"].values
    rows = np.arange(120 * HZ, len(d) - longest - 1)       # 2 min of GPS first
    rows = rows[v[rows] > 3]
    last = np.searchsorted(fixes, rows, side="right") - 1
    rows, last = rows[last >= 0], last[last >= 0]
    keep = rows - fixes[last] <= 15 * HZ
    if "session" in d:                                     # the truth jumps between sessions
        session = d["session"].values
        keep &= (session[rows] == session[rows + longest]) & (session[rows] == session[fixes[last]])
    rows = rows[keep]
    return sorted(rng.choice(rows, size=min(n, len(rows)), replace=False).tolist()) if len(rows) else []


def test_drive(name, d, make_run, rng, n_starts, methods):
    from .track import gps_fix_rows
    fixes = gps_fix_rows(d["gps_lat"].values, d["gps_lon"].values, d["gps_speed"].values, d["gps_course"].values)
    starts = pick_starts(d, fixes, rng, n_starts)
    if not starts:
        return []
    last_fix = [int(fixes[fixes <= s][-1]) for s in starts]
    run = make_run(sorted(set(starts) | set(last_fix)))
    tx, ty = run.t.frame.to_xy(d["true_lat"].values, d["true_lon"].values)
    v_true = d["true_speed"].values
    longest = max(TUNNEL_LENGTHS_S) * HZ
    rows = []
    for s in starts:
        tracks = {m: run.tunnel(s, longest, cfg) for m, cfg in methods.items()}
        f = run.t.fixes[run.t.fixes <= s][-1]
        v0, c0 = d["gps_speed"].values[f], np.radians(d["gps_course"].values[f])
        gyro_ok, compass_ok = run.calibration_at(s)
        for L in TUNNEL_LENGTHS_S:
            end = s + L * HZ - 1
            dist = v_true[s:end + 1].sum() / HZ
            if dist < 20:
                continue
            t = (end - f) / HZ
            est = {"1 last GPS": (run.t.gps_x[f] + v0 * t * np.sin(c0), run.t.gps_y[f] + v0 * t * np.cos(c0))}
            est.update({m: (x[L * HZ - 1], y[L * HZ - 1]) for m, (x, y) in tracks.items()})
            for m, (x, y) in est.items():
                e = float(np.hypot(x - tx[end], y - ty[end]))
                rows.append({"drive": name, "start": s, "tunnel_s": L, "method": m, "distance_m": round(dist, 1), "error_m": round(e, 1), "drift_pct": round(100 * e / dist, 2), "gyro_calibrated": gyro_ok, "compass_calibrated": compass_ok})
    return rows


def job(path, model_template, map_dir, per_drive=15, hirate_dir=None, practice=True, tyre=True, practice_road_source="frozen"):
    """One recording with the full system, as in test_sixphone_nav.py. model_template may contain {car}."""
    key = os.path.basename(path)[:-4]
    car, env, rec, phone = key.split("__")
    recording = f"{car}__{env}__{rec}"
    d = pd.read_pickle(path)
    methods = dict(METHODS)
    obd = None
    if d["real_obd"].isna().all():
        methods = {m: c for m, c in methods.items() if c.speed_source != "vehicle"}
    else:
        obd = np.round(d["real_obd"].values[::HZ] * 3.6) / 3.6
    high = own_features(Path(hirate_dir) / f"{key}.npz") if hirate_dir else None
    vib = vibration(key) if tyre else None

    def make_run(save_at):
        return build(d, model_template.replace("{car}", car), map_dir, recording, practice, vib, high, None, save_at, obd, practice_road_source)
    rows = test_drive(recording, d, make_run, np.random.default_rng(sum(map(ord, key))), per_drive, methods)
    ok = np.r_[0, np.cumsum(d.truth_ok.values.astype(int))]
    out = []
    for r in rows:
        s, n = int(r["start"]), int(r["tunnel_s"]) * HZ
        if ok[min(s + n, len(d))] - ok[s] == n:
            out.append({**r, "phone": phone, "env": env, "car": car, "rec": recording})
    return out
