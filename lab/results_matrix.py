"""One table of the frozen system's results on every dataset, from the saved result files (nothing is rerun).
Phone sensors + road map ("6 FULL+map"), per outage length: median drift, total error / total distance with a 95% interval bootstrapped by recording,
share of outages under 10%, median and 95th-percentile error in metres. usage: python3 lab/results_matrix.py [METHOD]"""
import glob
import sys

import common
import numpy as np
import pandas as pd

import idr_all_in_one_new as I

METHOD = sys.argv[1] if len(sys.argv) > 1 else "6 FULL+map"
O = common.HERE + "/../out"


def nav(tag):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{O}/sixphone_nav_{tag}.csv"))], ignore_index=True)


def iovnbd(mode):
    d = pd.read_csv(f"{O}/final_v16/tunnel_results_{mode}.csv")
    d = d[~d.drive.isin(I.VALIDATION_DRIVES)].copy()
    d["rec"] = d.drive.map(I.recording)
    return d


SETS = [
    ("IO-VNBD, UK, 24 unseen drives, dataset phone GPS", lambda: iovnbd("phone")),
    ("IO-VNBD, simulated 1 Hz phone GPS", lambda: iovnbd("1hz")),
    ("Six-phone, China, car left out", lambda: nav("six_v16")),
    ("  of which highway", lambda: nav("six_v16").query("env == 'Highway'")),
    ("comma2k19, California, no comma in training", lambda: nav("restnc16_c*")),
    ("GSDC 2023, California, 15 new phones", lambda: nav("gsdc_v16")),
    ("  of which highway", lambda: nav("gsdc_v16").query("env == 'Highway'")),
    ("  of which street", lambda: nav("gsdc_v16").query("env == 'Street'")),
    ("UrbanNav Hong Kong, deep urban", lambda: nav("hk_c")),
    ("STRIDE, Bangladesh city", lambda: nav("st_16")),
    ("RoadSens-4M, Bangladesh city", lambda: nav("rs_16")),
]


def stats(q, rng):
    recs = q.rec.unique()
    boots = []
    for _ in range(1000):
        pick = rng.choice(recs, len(recs))
        b = pd.concat([q[q.rec == r] for r in pick])
        boots.append(100 * b.error_m.sum() / b.distance_m.sum())
    return dict(n=len(q), recs=len(recs), median=q.drift_pct.median(), total=100 * q.error_m.sum() / q.distance_m.sum(),
                lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5), u10=100 * (q.drift_pct < 10).mean(), med_m=q.error_m.median(), p95_m=q.error_m.quantile(.95))


rows = []
rng = np.random.default_rng(0)
for name, load in SETS:
    d = load()
    if "rec" not in d:
        d["rec"] = d["drive"]
    d = d[d.method == METHOD]
    for L in (30, 60, 120):
        q = d[d.tunnel_s == L]
        if len(q):
            rows.append(dict(set=name, s=L, **stats(q, rng)))
T = pd.DataFrame(rows)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 50)
T.to_csv(common.HERE + "/out/results_matrix.csv", index=False)
print(METHOD)
print(T.round(1).to_string(index=False))
