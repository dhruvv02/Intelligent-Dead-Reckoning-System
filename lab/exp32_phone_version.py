"""How accurate is the version that runs on the phone? It has no wheel tracker, own-stop or own-car learning, and practice outages without the road variant. Same outages as the frozen v16 run in out/sixphone_nav_ns_c.csv.
usage: python3 lab/exp32_phone_version.py"""
import glob
import os
import pickle
import sys
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as legacy
import practice
import test_sixphone_nav as nav


def job(path):
    nav.setup(dict(V11=True, ANCHOR=True, CARRY=True))
    key = os.path.basename(path)[:-4]
    car, env, rec, phone = key.split("__")
    recording = f"{car}__{env}__{rec}"
    d = pd.read_pickle(path)
    with open(config.OUT / f"trees_final_without_{car}.pkl", "rb") as f:
        models = pickle.load(f)
    models = practice.PracticeModels(models, d["gps_speed"].values[::legacy.HZ].astype(float), None)
    legacy.METHODS = {m: c for m, c in legacy.METHODS.items() if m in ("2 gyro", "5 FULL", "6 FULL+map")}
    rows, _ = legacy.test_drive(recording, d, models, np.random.default_rng(sum(map(ord, key))), 15)
    ok = np.r_[0, np.cumsum(d.truth_ok.values.astype(int))]
    return [{**r, "phone": phone, "env": env, "car": car} for r in rows if ok[min(int(r["start"]) + int(r["tunnel_s"]) * legacy.HZ, len(d))] - ok[int(r["start"])] == int(r["tunnel_s"]) * legacy.HZ]


if __name__ == "__main__":
    paths = sorted(p for p in glob.glob(f"{HERE}/out/nav_sample/*.pkl") if not os.path.basename(p).startswith("._"))
    with ProcessPoolExecutor(5) as pool:
        r = pd.DataFrame(sum(pool.map(job, paths), []))
    r.to_csv(f"{HERE}/out/exp32_phone_version.csv", index=False)
    full = pd.read_csv(config.OUT / "sixphone_nav_ns_c.csv")
    k = ["drive", "phone", "start", "tunnel_s", "method"]
    q = r.merge(full[k + ["error_m"]], on=k, suffixes=("_phone", "_full"))
    f = lambda g: pd.Series(dict(n=len(g), phone_total=100 * g.error_m_phone.sum() / g.distance_m.sum(), full_total=100 * g.error_m_full.sum() / g.distance_m.sum(), phone_median=(100 * g.error_m_phone / g.distance_m).median(), full_median=(100 * g.error_m_full / g.distance_m).median(), phone_under10=(100 * (g.error_m_phone / g.distance_m < .1)).mean(), full_under10=(100 * (g.error_m_full / g.distance_m < .1)).mean()))
    print(q.groupby(["method", "tunnel_s"]).apply(f, include_groups=False).round(1).to_string())
    print(q[q.tunnel_s == 60].groupby(["method", "env"]).apply(f, include_groups=False).round(1).to_string())
