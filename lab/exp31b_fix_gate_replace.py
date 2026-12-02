"""exp31 dropped a doubtful fix altogether, so outages began from an older fix with a stale speed, and jumps made results worse. Here a doubtful fix keeps its time, speed and course, and only its position
is replaced by the prediction from the last accepted fix. Limits unchanged. Validation drives first, then the six-phone sample. usage (from idr_advanced): python3 lab/exp31b_fix_gate_replace.py"""
import math
import os
import pickle
import shutil
import sys
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("EXP31_SCRATCH", "/tmp/exp31_jumps"))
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
import test_sixphone_nav as nav
from exp31_fix_gate import GATE_MAX_DROPPED, GATE_MAX_GAP_S, KEEP, N_STARTS, corrupt, predicted

GATE_ON = False
V16 = dict(V11=True, OWNSTOP=True, ANCHOR=True, TYRE=True, PRACTICE=True, PRACTICE_KEEP_CHECK=True, CARRY=True, OWN=True, MODELS="out/trees_final_without_{car}.pkl")


def replace_doubtful(fixes, xs, ys, speed, course):
    """Moves doubtful fixes to where the last accepted fix predicts them. Returns how many were moved."""
    good, doubt, dropped, n = None, None, 0, 0
    orig_x, orig_y = xs.copy(), ys.copy()
    for f in fixes:
        f = int(f)
        if good is None or (f - good) / I.HZ > GATE_MAX_GAP_S or dropped >= GATE_MAX_DROPPED:
            good, doubt, dropped = f, None, 0
            continue
        px, py, allowed = predicted(orig_x, orig_y, speed, course, good, f)
        if math.hypot(orig_x[f] - px, orig_y[f] - py) <= allowed:
            good, doubt, dropped = f, None, 0
            continue
        if doubt is not None:
            qx, qy, allowed2 = predicted(orig_x, orig_y, speed, course, doubt, f)
            if math.hypot(orig_x[f] - qx, orig_y[f] - qy) <= allowed2:
                good, doubt, dropped = f, None, 0
                continue
        xs[f], ys[f] = px, py
        doubt = f
        dropped += 1
        n += 1
    return n


def install_fix_gate():
    """Add to engine_v11 if adopted. Runs before the GPS-on pass, so the filter, the anchor and trusted_fix see the corrected position."""
    if hasattr(I.DriveRun, "_gate_plain_pass"):
        return
    I.DriveRun._gate_plain_pass = I.DriveRun._gps_on_pass

    def gps_on_pass(self, save_at):
        if GATE_ON:
            self.gps_x, self.gps_y = self.gps_x.copy(), self.gps_y.copy()
            self.gate_moved = replace_doubtful(self.fixes, self.gps_x, self.gps_y, self.d["gps_speed"].values, np.radians(self.d["gps_course"].values))
        return I.DriveRun._gate_plain_pass(self, save_at)
    I.DriveRun._gps_on_pass = gps_on_pass


def io_job(a):
    global GATE_ON
    name, mode, idx, kind = a
    engine_v11.install()
    engine_v11.install_gravity_yaw()
    engine_v11.install_own_stop()
    engine_v11.install_good_anchor()
    engine_v11.install_carry_forward()
    install_fix_gate()
    GATE_ON = True
    I.METHODS = {m: c for m, c in I.METHODS.items() if m in KEEP}
    d = pd.read_pickle(config.DRIVES_FILE)[name]
    with open(config.OUT / "trees_final.pkl", "rb") as f:
        models = pickle.load(f)
    if mode == "1hz":
        d = I.simulate_1hz_phone_gps(d, seed=idx)
    if kind == "jumps":
        d, _ = corrupt(d, idx)
    rows, _ = I.test_drive(name, d, models, np.random.default_rng(1000 + idx), N_STARTS)
    r = pd.DataFrame(rows)
    r["mode"], r["kind"], r["gated"] = mode, kind, True
    return r


def six_job(a):
    global GATE_ON
    path, kind, gated = a
    nav.setup(V16)
    install_fix_gate()
    GATE_ON = gated
    if kind == "jumps":
        d, _ = corrupt(pd.read_pickle(path), sum(map(ord, os.path.basename(path))))
        path = str(SCRATCH / os.path.basename(path))
        d.to_pickle(path)
    r = pd.DataFrame(nav.job((path, V16)))
    r["kind"], r["gated"] = kind, gated
    return r


def table(r, keys):
    g = r.groupby(keys)
    return pd.DataFrame(dict(n=g.size(), median=g.drift_pct.median(), total=g.error_m.sum() / g.distance_m.sum() * 100, under10=g.drift_pct.apply(lambda v: (v < 10).mean() * 100), p95_m=g.error_m.quantile(.95))).round(2)


if __name__ == "__main__":
    SCRATCH.mkdir(parents=True, exist_ok=True)
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    paths = sorted(str(p) for p in (HERE / "out" / "nav_sample").glob("*.pkl") if not p.name.startswith("._"))
    with ProcessPoolExecutor(5) as pool:
        io = pd.concat(list(pool.map(io_job, [(n, m, order.index(n), k) for n in names for m in ("phone", "1hz") for k in ("clean", "jumps")])), ignore_index=True)
        base = pd.read_csv(HERE / "out" / "exp31_drop.csv")
        base = base[~base.gated]
        io_all = pd.concat([base, io], ignore_index=True)
        io_all.to_csv(HERE / "out" / "exp31b_io.csv", index=False)
        pd.set_option("display.width", 170)
        for mode in ("phone", "1hz"):
            print(mode); print(table(io_all[(io_all["mode"] == mode) & (io_all.method == "6 FULL+map")], ["tunnel_s", "kind", "gated"]).to_string(), flush=True)
        six = pd.concat(list(pool.map(six_job, [(p, k, g) for p in paths for k, g in (("clean", False), ("clean", True), ("jumps", False), ("jumps", True))])), ignore_index=True)
    six.to_csv(HERE / "out" / "exp31b_six.csv", index=False)
    print("six-phone sample"); print(table(six[six.method == "6 FULL+map"], ["tunnel_s", "kind", "gated"]).to_string())
    shutil.rmtree(SCRATCH, ignore_errors=True)
