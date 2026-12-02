"""exp37: is the speed model's own sigma honest? On IO-VNBD validation windows (as exp35), compares the anchored model's per-second sigma
with its real speed error: Pearson r of sigma and |error|, coverage of +-1 and +-2 sigma, and the same by seconds since the anchor.
usage: python3 lab/exp37_calibration.py MODELS.pkl"""
import pickle
import sys

import common
import numpy as np
import pandas as pd

import exp34_random_forest as E
import idr_all_in_one_new as I

m = pickle.load(open(sys.argv[1], "rb"))
if len(sys.argv) > 2:                      # the exp36 patch, so hsig models report their own sigma
    import exp36_variants as V
    V.patch(1.0, 0.0)
drives = {k: d for k, d in pd.read_pickle(E.config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
val = {k: d for k, d in drives.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
Vt, Vy, Vn = I.training_table(val)
rng = np.random.default_rng(37)
rows = []
for n in sorted(val):
    msk = Vn == n
    F, v = Vt[msk][m.columns].values, Vy[msk]
    starts = np.flatnonzero(v[:len(v) - 121] > 3)
    for a in rng.choice(starts, min(60, len(starts)), replace=False):
        speed, sigma = m.predict_anchored(F, int(a), float(v[a]), 120)
        t = np.arange(1, len(speed) + 1)
        rows.append(pd.DataFrame(dict(drive=n, s=t, err=speed - v[a + t], sigma=sigma)))
R = pd.concat(rows, ignore_index=True)
z = np.abs(R.err) / R.sigma
print("seconds", len(R), "Pearson r(sigma, |err|) %.2f" % np.corrcoef(R.sigma, np.abs(R.err))[0, 1], "coverage 1 sigma %.1f%% (68.3)  2 sigma %.1f%% (95.4)" % (100 * (z < 1).mean(), 100 * (z < 2).mean()), "RMS z %.2f" % np.sqrt((z ** 2).mean()))
for lo, hi in [(1, 10), (10, 30), (30, 60), (60, 121)]:
    q = R[(R.s >= lo) & (R.s < hi)]; zq = np.abs(q.err) / q.sigma
    print(f"  {lo:3d}-{hi - 1:3d} s: sigma {q.sigma.mean():.2f} m/s, RMS error {np.sqrt((q.err ** 2).mean()):.2f} m/s, 1 sigma {100 * (zq < 1).mean():.0f}%, 2 sigma {100 * (zq < 2).mean():.0f}%")
by_drive = R.groupby("drive").apply(lambda q: pd.Series(dict(rms_err=np.sqrt((q.err ** 2).mean()), mean_sigma=q.sigma.mean())), include_groups=False)
print("between drives: r(mean sigma, RMS error) %.2f" % np.corrcoef(by_drive.mean_sigma, by_drive.rms_err)[0, 1])
print(by_drive.round(2).to_string())
R.to_csv(common.HERE + "/out/exp37_calibration.csv", index=False)
