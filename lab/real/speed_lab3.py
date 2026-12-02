"""Two more speed ideas, each ride tested with models that never saw it: train only on rides with the usual mount, and correct the model against GPS earlier in the same ride. usage: python3 speed_lab3.py DATA.pkl"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE)]
import numpy as np
import pandas as pd

import config
from idr.models import load_models
from train_vehicle import fit, stretches

R = pickle.load(open(sys.argv[1], "rb"))
columns = load_models(config.OUT / "trees_final.pkl").columns
OTHER_MOUNT = "14-13-27"
KEPT = [r for r in R if OTHER_MOUNT not in r["name"]]


def z_of(r):
    return np.c_[r["F"][:, [r["columns"].index(c) for c in columns]], r["H"]]


def job(a):
    k, usual_only = a
    r = KEPT[k]
    pool = [q for q in (KEPT if usual_only else R) if q is not r]
    m = fit(pool, columns)
    z, v = z_of(r), r["v"]
    rows = []
    spans = stretches(v, 8)

    def predict(a0, t):
        return np.clip(v[a0] + m.predict(np.c_[z[t], z[t] - z[a0], np.full(len(t), v[a0]), t - a0].astype(np.float32)), 0, None)

    for L in (15, 30):
        for s, e in stretches(v, L + 1):
            for a0 in range(s, e - L, 5):
                if v[a0] <= 2:
                    continue
                t = np.arange(a0 + 1, a0 + 1 + L)
                p = predict(a0, t)
                # practice: how was the model wrong in stretches of GPS that ended before this one started?
                gaps = []
                for s2, e2 in spans:
                    if e2 > a0:
                        e2 = a0
                    for a1 in range(s2, e2 - 10, 4):
                        t1 = np.arange(a1 + 1, min(a1 + 21, e2))
                        if a1 >= a0 - 300 and len(t1) >= 8 and v[a1] > 2:
                            gaps.append((v[t1] - predict(a1, t1)).mean())
                row = dict(L=L, truth=v[t].sum(), err=abs(p.sum() - v[t].sum()))
                for K in (5, 20):
                    c = len(gaps) / (len(gaps) + K) * np.mean(gaps) if gaps else 0.0
                    row[f"err_k{K}"] = abs(np.clip(p + c, 0, None).sum() - v[t].sum())
                rows.append(row)
    return r["name"][-8:], rows


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        for label, usual in (("all rides in training", False), ("usual mount only", True)):
            res = list(pool.map(job, [(k, usual) for k in range(len(KEPT))]))
            d = pd.DataFrame([x for _, rs in res for x in rs])
            for L in (15, 30):
                q = d[d.L == L]
                print(f"{label:24s} {L} s: plain {100 * q.err.sum() / q.truth.sum():5.1f}%  corrected (weak) {100 * q.err_k20.sum() / q.truth.sum():5.1f}%  corrected (strong) {100 * q.err_k5.sum() / q.truth.sum():5.1f}%  windows {len(q)}")
            print("   30 s by ride:", " ".join(f"{n} {100 * sum(x['err'] for x in rs if x['L'] == 30) / max(sum(x['truth'] for x in rs if x['L'] == 30), 1):.1f}" for n, rs in res), flush=True)
