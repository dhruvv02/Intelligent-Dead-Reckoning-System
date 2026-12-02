"""How sure are we of the gains? Paired comparison on the same outages, bootstrapped by recording, because outages in one recording are not independent.
Prints the change and its 95 % interval for median drift, total error and share under 10 %. From saved results; nothing is rerun."""
import glob

import numpy as np
import pandas as pd

OUT = "out"
rd = lambda l: pd.read_csv(f"{OUT}/sixphone_nav_{l}.csv")
many = lambda stem: pd.concat([rd(f"{stem}_c{k}") for k in range(6, 11)])
PAIRS = [("Six-phone: carry-forward", rd("six_x"), rd("six_v16")), ("Comma, no comma in training: carry-forward", many("restncx"), many("restnc16")), ("Comma, car 1 trees: carry-forward", many("restx"), many("rest16")), ("Six-phone: v14 to v16", rd("six_allcomma"), rd("six_v16")), ("Comma, no comma in training: v14 to v16", many("rest_nocomma"), many("restnc16")), ("Comma, car 1 trees: v14 to v16", many("rest_car1"), many("rest16"))]
BOOT = 2000


def stats(q):
    return np.array([q.drift_a.median(), 100 * q.err_a.sum() / q.dist.sum(), 100 * (q.drift_a < 10).mean(), q.drift_b.median(), 100 * q.err_b.sum() / q.dist.sum(), 100 * (q.drift_b < 10).mean()])


rows = []
for name, a, b in PAIRS:
    for L in (30, 60, 120):
        x = a[(a.method == "6 FULL+map") & (a.tunnel_s == L)]
        y = b[(b.method == "6 FULL+map") & (b.tunnel_s == L)]
        keys = ["drive", "start"] + (["phone"] if "phone" in x else [])
        m = x.merge(y, on=keys, suffixes=("_a", "_b"))
        q = pd.DataFrame(dict(group=m.rec_a if "rec_a" in m else m.drive, drift_a=m.drift_pct_a, drift_b=m.drift_pct_b, err_a=m.error_m_a, err_b=m.error_m_b, dist=m.distance_m_a))
        groups = [g for _, g in q.groupby("group")]
        rng = np.random.default_rng(0)
        samples = []
        for _ in range(BOOT):
            pick = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]) if len(groups) > 1 else q.sample(len(q), replace=True, random_state=int(rng.integers(1e9)))
            s = stats(pick)
            samples.append(s[3:] - s[:3])
        low, high = np.percentile(samples, [2.5, 97.5], axis=0)
        s = stats(q)
        rows.append(dict(data=name, L=L, n=len(q), recordings=len(groups), median=f"{s[0]:.1f} to {s[3]:.1f} [{low[0]:+.1f}, {high[0]:+.1f}]", total=f"{s[1]:.1f} to {s[4]:.1f} [{low[1]:+.1f}, {high[1]:+.1f}]", under10=f"{s[2]:.1f} to {s[5]:.1f} [{low[2]:+.1f}, {high[2]:+.1f}]", sure="yes" if high[1] < 0 or low[2] > 0 else "no"))
pd.set_option("display.width", 200, "display.max_colwidth", 60)
print(pd.DataFrame(rows).to_string(index=False))
print("Single recording sets (Hong Kong) resample outages, which overstates certainty because those outages overlap.")
