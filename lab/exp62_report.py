"""Pooled comparison of exp62 variants over the five development sets, against no analog and against v17's analog (900 s)."""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
base_io = f"{R}/lab/out/exp36_full_hgb_s1.0_e0.0.csv"
v17_io = f"{R}/lab/out/exp36_full_hgb_s1.0_e0.0_an0.05-1.0-0.6h900.csv"
base_c = {k: f"{R}/out/sixphone_nav_x36_hgb_c{k}.csv" for k in (2, 3, 4, 5)}
v17_c = {2: f"{R}/out/sixphone_nav_x61_h900_c2.csv", 3: f"{R}/out/sixphone_nav_x59_h900_c3.csv", 4: f"{R}/out/sixphone_nav_x59_h900_c4.csv", 5: f"{R}/out/sixphone_nav_x61_h900_c5.csv"}
VAR = {"pls6": "_metricpls6", "pls10": "_metricpls10", "ivw": "_fuseivw", "pls6ivw": "_metricpls6_fuseivw", "sm5": "_smooth5", "pls6ivwsm5": "_metricpls6_fuseivw_smooth5"}
for lab, suf in VAR.items():
    io = f"{R}/lab/out/exp36_full_hgb_s1.0_e0.0_an0.05-1.0-0.6h900{suf}.csv"
    cs = {k: f"{R}/out/sixphone_nav_x62_{lab}_c{k}.csv" for k in (2, 3, 4, 5)}
    if not os.path.exists(io) or not all(os.path.exists(c) for c in cs.values()):
        print(lab, "not finished"); continue
    for ref_name, ref_io, ref_c in (("vs no analog", base_io, base_c), ("vs v17", v17_io, v17_c)):
        args = [ref_io, io] + sum(([ref_c[k], cs[k]] for k in (2, 3, 4, 5)), [])
        out = subprocess.run([sys.executable, f"{HERE}/pooled.py"] + args, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        print(f"{lab:12s} {ref_name:13s} {out}")
