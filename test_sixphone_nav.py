"""Full navigation on the six-phone drives with real phone GPS: cars, phones and a country the trees never trained on.
OBD results use the real ELM327 readings in the data. Only outages with usable RTK truth count.
usage: python3 test_sixphone_nav.py LABEL [NAME=VALUE ...]"""
import glob
import json
import os
import pickle
import sys
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as legacy
import regime_trees  # noqa: F401  needed to load two-regime models

DRIVES = os.environ.get("NAV_DRIVES", f"{config.T7}/drives10hz")   # set both to test another dataset
MAPS = Path(os.environ.get("NAV_MAPS", f"{config.T7}/maps"))
PER_DRIVE = int(os.environ.get("NAV_PER_DRIVE", 15))


def setup(over):
    legacy.MAP_DIR = MAPS
    if over.get("V11"):
        import engine_v11
        engine_v11.install()
        engine_v11.install_gravity_yaw()
        for k, v in over.items():
            if k.startswith("GRAVITY_") or k.startswith("STOP_BIAS_"):
                setattr(engine_v11, k, v)
        if over.get("OWNSTOP"):
            engine_v11.install_own_stop()
        if over.get("ANCHOR"):
            engine_v11.install_good_anchor()
        if over.get("CARRY"):
            engine_v11.install_carry_forward()
        if over.get("STOPBIAS"):
            engine_v11.install_stop_bias()
    over = {k: v for k, v in over.items() if k not in ("V11", "MODELS", "OWN", "OWNSTOP", "ANCHOR", "OWNCNN", "TYRE", "PRACTICE", "PRACTICE_KEEP_CHECK", "CARRY", "LOCK_SD", "STOPBIAS") and not k.startswith("GRAVITY_") and not k.startswith("STOP_BIAS_")}
    if os.environ.get("EXP_HOLDMAP"):                      # baseline for the paper: held entrance speed + gyro + the road map, no learned speed
        legacy.METHODS = {"2 gyro": legacy.METHODS["2 gyro"], "2m gyro+map": legacy.FilterSettings(use_compass=False, use_ai_speed=False, use_stop_detector=False, use_anchored_ai=False, use_map=True)}
        legacy.METHODS[legacy.FULL] = legacy.METHODS["2 gyro"]   # the example chart asks for these names: aliases of the baseline here, not read
        legacy.BEST = "2m gyro+map"
    else:
        legacy.METHODS = {m: c for m, c in legacy.METHODS.items() if m in ("1 last GPS", "2 gyro", "5 FULL", legacy.BEST, "8 vehicle speed+map")}
    for k, v in over.items():
        setattr(legacy, k, v) if hasattr(legacy, k) else setattr(legacy.FilterSettings, k, v)

    def real_obd(drive):                                   # the dongle's real readings, one value per second
        return np.round(drive["real_obd"].values[::legacy.HZ] * 3.6) / 3.6
    legacy.DriveRun._obd_speed = staticmethod(real_obd)


def vibration(key):
    """100 Hz vertical vibration for this drive, from wherever that dataset keeps it."""
    if key.startswith("comma_"):
        return np.load(f"{config.T7}/comma_vert/{key}.npy")
    path = f"{config.T7}/raw100/{key}.npz"
    if os.path.exists(path):
        with np.load(path) as z:
            return z["x"][:, 0]
    return np.load(f"{config.T7}/other_vert/{key}.npy")


def job(a):
    path, over = a
    setup(over)
    key = os.path.basename(path)[:-4]
    car, env, rec, phone = key.split("__")
    recording = f"{car}__{env}__{rec}"
    d = pd.read_pickle(path)
    if d["real_obd"].isna().all():                         # no vehicle speed in this recording, so no OBD method
        legacy.METHODS = {m: c for m, c in legacy.METHODS.items() if c.speed_source != "vehicle"}
    trained = over.get("MODELS")                           # a name with {car} is trained without that car
    with open(trained.replace("{car}", car) if trained else config.HGB_BASELINE_FILE, "rb") as f:
        models = pickle.load(f)
    if over.get("PRACTICE"):                               # practice outages, before own-car learning and the tracker
        import practice
        if not over.get("PRACTICE_KEEP_CHECK"):
            practice.install_self_check_override(legacy)
        on_gps = d.copy()                                  # the road before the outage comes from GPS, as it would live
        on_gps["true_lat"], on_gps["true_lon"] = d["gps_lat"], d["gps_lon"]
        fixed = on_gps[on_gps.gps_lat != 0]
        road = legacy.road_track(recording, on_gps) if len(fixed) == len(on_gps) else legacy.road_track(recording, d)
        models = practice.PracticeModels(models, d["gps_speed"].values[::legacy.HZ].astype(float), road)
        practising = models
    if over.get("OWN"):                                    # learn from this car's own recent GPS and high-rate vibration
        from own_car import OwnCarBlend
        with np.load(Path(os.environ.get("NAV_HIRATE", config.OUT / "hirate")) / f"{key}.npz", allow_pickle=False) as z:
            high = np.c_[z["F"], pd.DataFrame(z["B"]).dropna(axis=1, how="all").rolling(5, min_periods=1).mean().values, z["B"][:, ~np.isnan(z["B"]).all(0)]]
        gps = d["gps_speed"].values[::legacy.HZ].astype(float)
        n = min(len(high), len(gps))
        E = None
        if over.get("OWNCNN"):
            E = np.load(f"{config.T7}/embeddings/{key}.npy")
            n = min(n, len(E))
            E = E[:n]
        models = OwnCarBlend(models, high[:n], gps[:n], E)
    if over.get("TYRE"):                                   # wheel-rotation tracker, on the 100 Hz vertical vibration
        import tyre
        tyre.install_self_check_override(legacy)
        memory = json.loads(os.environ.get("NAV_TYRE_MEMORY", "{}"))         # {car: ratio}, learned from this car's other drives
        tracker = tyre.TyreTracker(vibration(key), d["gps_speed"].values[::legacy.HZ].astype(float), memory.get(car))
        models = tyre.TyreModels(models, tracker)
        if over.get("PRACTICE"):
            gps_now = d["gps_speed"].values[::legacy.HZ]
            practising.tracker_covers = lambda start: tracker.ratio(start) is not None and gps_now[min(start, len(gps_now) - 1)] >= tracker.GATE
    if over.get("LOCK_SD"):                                # experiment: the map trusts speed more while the wheel tracker covers the outage
        plain = legacy.DriveRun.__dict__.get("_lock_plain") or legacy.DriveRun.tunnel
        legacy.DriveRun._lock_plain = plain
        wide, narrow = legacy.MAP_SPEED_SCALE_SD, float(over["LOCK_SD"])

        def tunnel(self, start, n_rows, settings=None):
            sec = self.outage_start(start) // legacy.HZ
            covered = tracker.ratio(sec) is not None and self.d["gps_speed"].values[sec * legacy.HZ] >= tracker.GATE
            legacy.MAP_SPEED_SCALE_SD = narrow if covered else wide
            try:
                return plain(self, start, n_rows, settings)
            finally:
                legacy.MAP_SPEED_SCALE_SD = wide
        legacy.DriveRun.tunnel = tunnel
    rows, _ = legacy.test_drive(recording, d, models, np.random.default_rng(abs(hash(key)) % 100000 if False else sum(map(ord, key))), PER_DRIVE)
    ok = np.r_[0, np.cumsum(d.truth_ok.values.astype(int))]
    out = []
    for r in rows:
        s, n = int(r["start"]), int(r["tunnel_s"]) * legacy.HZ
        if ok[min(s + n, len(d))] - ok[s] == n:
            out.append({**r, "phone": phone, "env": env, "car": car, "rec": recording})
    return out


def main():
    label = sys.argv[1]
    over = {k: json.loads(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
    paths = sorted(p for p in glob.glob(f"{DRIVES}/*.pkl") if not os.path.basename(p).startswith("._"))
    with ProcessPoolExecutor(6) as pool:
        rows = sum(pool.map(job, [(p, over) for p in paths]), [])
    r = pd.DataFrame(rows)
    r.to_csv(config.OUT / f"sixphone_nav_{label}.csv", index=False)
    pd.set_option("display.width", 170)
    table = lambda g: g.apply(lambda q: pd.Series(dict(median=q.drift_pct.median(), total=100 * q.error_m.sum() / q.distance_m.sum(), under10=100 * (q.drift_pct < 10).mean(), p90=q.drift_pct.quantile(.9))), include_groups=False).round(1)
    print(label, over, "outages per length", r[r.method == legacy.BEST].groupby("tunnel_s").size().to_dict())
    print(table(r.groupby(["method", "tunnel_s"])).unstack("tunnel_s").to_string())
    print("\n60 s, development car against confirmation car:")
    print(table(r[r.tunnel_s == 60].groupby(["car", "method"])).to_string())
    print("\n60 s, by road type:")
    print(table(r[r.tunnel_s == 60].groupby(["env", "method"])).to_string())


if __name__ == "__main__":
    main()
