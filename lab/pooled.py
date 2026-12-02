"""Pooled paired change over several (base, variant) pairs of result files, interval bootstrapped by set/drive.
usage: python3 lab/pooled.py BASE1 VAR1 BASE2 VAR2 ..."""
import sys

import numpy as np
import pandas as pd

K = ["drive", "start", "tunnel_s", "mode"]
parts = []
for i in range(1, len(sys.argv), 2):
    a, b = pd.read_csv(sys.argv[i]), pd.read_csv(sys.argv[i + 1])
    for d in (a, b):
        if "mode" not in d:
            d["mode"] = "x"
        if "phone" in d:
            d["drive"] = d["drive"].astype(str) + "/" + d["phone"].astype(str)
    a = a[a.method == "6 FULL+map"].set_index(K)[["error_m", "distance_m"]]
    b = b[b.method == "6 FULL+map"].set_index(K)[["error_m"]].rename(columns={"error_m": "e2"})
    j = a.join(b, how="inner").reset_index()
    j["unit"] = f"{i}:" + j.drive.astype(str)
    parts.append(j)
J = pd.concat(parts)
tot = lambda q, c: 100 * q[c].sum() / q.distance_m.sum()
rng = np.random.default_rng(0)
units = J.unit.unique()
boot = [tot(s, "e2") - tot(s, "error_m") for s in (pd.concat([J[J.unit == u] for u in rng.choice(units, len(units))]) for _ in range(2000))]
print(f"pooled n={len(J)} total {tot(J, 'error_m'):.2f} -> {tot(J, 'e2'):.2f} ({tot(J, 'e2') - tot(J, 'error_m'):+.2f}, 95% {np.percentile(boot, 2.5):+.2f} to {np.percentile(boot, 97.5):+.2f}); units better {100 * np.mean([g.e2.sum() < g.error_m.sum() for _, g in J.groupby('unit')]):.0f}% of {len(units)}")
