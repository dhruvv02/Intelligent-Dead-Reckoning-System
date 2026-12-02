"""exp64: lifelong vehicle memory for Gated Analog Speed Matching. Builds, for each drive, its analog bank: one row every 5 s with the
model's 89 features and the phone's GPS speed (only where truth/GPS is there). The analog can then also match against this vehicle's
previous drives. Saved as /Volumes/T7/idr_data/analog_bank/<drive key>.npz with F, g.
usage: python3 lab/exp64_bank.py DRIVES_DIR [DRIVES_DIR ...]"""
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import common
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as I

OUT = f"{config.T7}/analog_bank"
COLUMNS = pickle.load(open(config.OUT / "trees_final.pkl", "rb")).columns


def one(path):
    key = os.path.basename(path)[:-4]
    dst = f"{OUT}/{key}.npz"
    if os.path.exists(dst):
        return key, "cached"
    d = pd.read_pickle(path)
    F = I.ai_features(d)[COLUMNS].values.astype(np.float32)
    g = d["gps_speed"].values[::I.HZ][:len(F)].astype(np.float32)
    ok = d["truth_ok"].values[::I.HZ][:len(F)].astype(bool) if "truth_ok" in d else np.ones(len(F), bool)
    rows = np.arange(60, len(F), 5)
    rows = rows[ok[rows] & np.isfinite(g[rows]) & (g[rows] >= 0)]
    np.savez(dst, F=F[rows], g=g[rows], t=rows)
    return key, len(rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(p for d in sys.argv[1:] for p in glob.glob(f"{d}/[!.]*.pkl"))
    with ProcessPoolExecutor(8) as pool:
        for key, n in pool.map(one, paths):
            print(key, n, flush=True)
