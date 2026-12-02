"""A gate on GPS fixes: a fix that disagrees with where the last accepted fix predicts the car should be is dropped, unless the next fix agrees with it (then we were wrong).
Reported accuracy is not used, since these jumps report a normal one. Repeats exp27: 15% of fixes jump 200 m. Validation drives, dataset phone GPS and simulated 1 Hz. usage (from idr_advanced): python3 lab/exp31_fix_gate.py"""
import math
import os
import pickle
import types
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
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
GATE_M, GATE_SHARE = I.FIX_CHECK_M, I.FIX_CHECK_SHARE      # the limits v10 already uses, not tuned here
GATE_MAX_GAP_S, GATE_MAX_DROPPED = 60.0, 3


def predicted(xs, ys, speed, course, g, f):
    dt, v = (f - g) / I.HZ, (speed[g] + speed[f]) / 2
    mid = math.atan2(math.sin(course[g]) + math.sin(course[f]), math.cos(course[g]) + math.cos(course[f]))
    return xs[g] + v * dt * math.sin(mid), ys[g] + v * dt * math.cos(mid), GATE_M + GATE_SHARE * v * dt


def gate(fixes, xs, ys, speed, course):
    """True for each fix to keep. Each decision uses only earlier fixes, plus the one fix after a doubtful one, which live means waiting for that fix before trusting either."""
    keep = np.ones(len(fixes), bool)
    good, doubt, dropped = None, None, 0
    for k, f in enumerate(fixes):
        f = int(f)
        if good is None or (f - good) / I.HZ > GATE_MAX_GAP_S or dropped >= GATE_MAX_DROPPED:
            good, doubt, dropped = f, None, 0
            continue
        px, py, allowed = predicted(xs, ys, speed, course, good, f)
        if math.hypot(xs[f] - px, ys[f] - py) <= allowed:
            good, doubt, dropped = f, None, 0
            continue
        if doubt is not None:
            px, py, allowed = predicted(xs, ys, speed, course, doubt, f)
            if math.hypot(xs[f] - px, ys[f] - py) <= allowed:       # two in a row agree with each other: they are right
                good, doubt, dropped = f, None, 0
                continue
        keep[k] = False
        doubt = f
        dropped += 1
    return keep


def install_fix_gate():
    """Removes rejected fixes before the GPS-on pass, so the filter, the calibrations and the choice of anchor all stop seeing them."""
    if hasattr(I.DriveRun, "_gate_plain_pass"):
        return
    I.DriveRun._gate_plain_pass = I.DriveRun._gps_on_pass

    def gps_on_pass(self, save_at):
        keep = gate(self.fixes, self.gps_x, self.gps_y, self.d["gps_speed"].values, np.radians(self.d["gps_course"].values))
        self.gate_seen, self.gate_kept = self.fixes, keep
        self.is_fix[self.fixes[~keep]] = False
        self.fixes = self.fixes[keep]
        return I.DriveRun._gate_plain_pass(self, save_at)
    I.DriveRun._gps_on_pass = gps_on_pass


def corrupt(d, seed):
    d = d.copy()
    lat, lon = d.gps_lat.values.copy(), d.gps_lon.values.copy()
    starts = np.flatnonzero((np.diff(lat, prepend=np.nan) != 0) | (np.diff(lon, prepend=np.nan) != 0))
    ends = np.r_[starts[1:], len(d)]
    rng = np.random.default_rng(seed)
    moved = []
    for a, b in zip(starts, ends):
        if lat[a] != 0 and rng.random() < SHARE:
            angle = rng.uniform(0, 2 * np.pi)
            lat[a:b] += JUMP_M * np.cos(angle) / I.M_PER_DEG
            lon[a:b] += JUMP_M * np.sin(angle) / (I.M_PER_DEG * np.cos(np.radians(lat[a])))
            moved.append(a)
    d["gps_lat"], d["gps_lon"] = lat, lon
    return d, np.array(moved, int)


def trusted_fix_lets_through(d, moved):
    """Share of moved fixes that v10's trusted_fix returns unchanged, so an outage starting there starts 200 m off."""
    fixes = I.gps_fix_rows(d)
    frame = I.LocalFrame(d.gps_lat.values[fixes[0]], d.gps_lon.values[fixes[0]])
    gx, gy = frame.to_xy(d.gps_lat.values, d.gps_lon.values)
    fake = types.SimpleNamespace(d=d, fixes=fixes, gps_x=gx, gps_y=gy)
    fake.predict_fix = types.MethodType(I.DriveRun.predict_fix, fake)
    fake.fix_agrees = types.MethodType(I.DriveRun.fix_agrees, fake)
    passed = [I.DriveRun.trusted_fix(fake, int(f)) == (gx[f], gy[f]) for f in moved]
    return float(np.mean(passed)) if passed else float("nan"), len(passed)


def job(a):
    name, mode, idx, kind, gated = a
    engine_v11.install()
    engine_v11.install_gravity_yaw()
    engine_v11.install_own_stop()
    engine_v11.install_good_anchor()
    engine_v11.install_carry_forward()
    if not hasattr(I.DriveRun, "_gate_plain_pass"):
        install_fix_gate()
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in KEEP}
    d = pd.read_pickle(config.DRIVES_FILE)[name]
    with open(config.OUT / "trees_final.pkl", "rb") as f:
        models = pickle.load(f)
    if mode == "1hz":
        d = I.simulate_1hz_phone_gps(d, seed=idx)
    moved = np.array([], int)
    if kind == "jumps":
        d, moved = corrupt(d, idx)
    stats = dict(drive=name, mode=mode, kind=kind, gated=gated)
    if kind == "jumps" and not gated:
        stats["trusted_pass"], stats["moved"] = trusted_fix_lets_through(d, moved)
    global GATE_ON
    plain = I.DriveRun._gate_plain_pass
    wrapped = I.DriveRun._gps_on_pass
    if not gated:
        I.DriveRun._gps_on_pass = plain
    try:
        fixes = I.gps_fix_rows(d)
        frame = I.LocalFrame(d.gps_lat.values[fixes[0]], d.gps_lon.values[fixes[0]])
        gx, gy = frame.to_xy(d.gps_lat.values, d.gps_lon.values)
        keep = gate(fixes, gx, gy, d["gps_speed"].values, np.radians(d["gps_course"].values))
        is_moved = np.isin(fixes, moved)
        stats["fixes"], stats["dropped"] = len(fixes), int((~keep).sum())
        stats["moved_dropped"] = int((~keep & is_moved).sum())
        stats["real_dropped"] = int((~keep & ~is_moved).sum())
        rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), N_STARTS)
    finally:
        I.DriveRun._gps_on_pass = wrapped
    r = pd.DataFrame(rows)
    r["mode"], r["kind"], r["gated"] = mode, kind, gated
    return r, stats


def table(r, keys):
    g = r.groupby(keys)
    return pd.DataFrame(dict(n=g.size(), median=g.drift_pct.median(), total=g.error_m.sum() / g.distance_m.sum() * 100, under10=g.drift_pct.apply(lambda v: (v < 10).mean() * 100), p95_m=g.error_m.quantile(.95))).round(2)


if __name__ == "__main__":
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    jobs = [(n, m, order.index(n), k, g) for n in names for m in ("phone", "1hz") for k in ("clean", "jumps") for g in (False, True)]
    with ProcessPoolExecutor(5) as pool:
        got = list(pool.map(job, jobs))
    r = pd.concat([g[0] for g in got], ignore_index=True)
    s = pd.DataFrame([g[1] for g in got])
    r.to_csv(HERE / "out" / "exp31_fix_gate.csv", index=False)
    s.to_csv(HERE / "out" / "exp31_stats.csv", index=False)
    pd.set_option("display.width", 170)
    print(s.groupby(["mode", "kind", "gated"])[["fixes", "dropped", "moved_dropped", "real_dropped"]].sum().to_string())
    print("trusted_fix let through, share of moved fixes:", s[s.trusted_pass.notna()].groupby("mode").apply(lambda g: round(float((g.trusted_pass * g.moved).sum() / g.moved.sum()), 3), include_groups=False).to_dict())
    for mode in ("phone", "1hz"):
        print(mode); print(table(r[(r["mode"] == mode) & (r.method == "6 FULL+map")], ["tunnel_s", "kind", "gated"]).to_string())
