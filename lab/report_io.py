"""Paired comparison on IO-VNBD validation: same outages, with and without the change."""
import numpy as np
import pandas as pd

a, b = pd.read_csv("lab/out/val_base.csv"), pd.read_csv("lab/out/val_carry.csv")
a, b = a[a.method == "6 FULL+map"], b[b.method == "6 FULL+map"]
m = a.merge(b, on=["drive", "mode", "start", "tunnel_s"], suffixes=("_a", "_b"))
print(len(a), len(b), len(m))
f = lambda q: pd.Series(dict(n=len(q), med_a=q.drift_pct_a.median(), med_b=q.drift_pct_b.median(), tot_a=100 * q.error_m_a.sum() / q.distance_m_a.sum(), tot_b=100 * q.error_m_b.sum() / q.distance_m_b.sum(), u10_a=100 * (q.drift_pct_a < 10).mean(), u10_b=100 * (q.drift_pct_b < 10).mean(), metres_a=q.error_m_a.median(), metres_b=q.error_m_b.median()))
pd.set_option("display.width", 170)
print(m.groupby(["mode", "tunnel_s"]).apply(f, include_groups=False).round(1).to_string())
