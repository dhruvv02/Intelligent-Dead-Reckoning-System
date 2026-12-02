"""Third and last gate variant. exp31 and exp31b hurt drive Vw3, whose fixes are far apart: predicting across a long gap is worse than a 200 m jump. Here a fix is dropped only if the last accepted fix is at most 15 s old,
the same limit the engine already uses for GPS pairs. Older than that, the fix is accepted. Compared with the ungated runs of exp31 and exp31b. usage (from idr_advanced): python3 lab/exp31c_fix_gate_short.py"""
import os
import shutil
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("EXP31_SCRATCH", "/tmp/exp31_jumps"))
os.environ["NAV_DRIVES"] = str(HERE / "out" / "nav_sample")
from concurrent.futures import ProcessPoolExecutor

import common
import matplotlib
matplotlib.use("Agg")
import pandas as pd

import config
import exp31_fix_gate as G
import idr_all_in_one_new as I
import test_sixphone_nav as nav

G.GATE_MAX_GAP_S = 15.0
V16 = dict(V11=True, OWNSTOP=True, ANCHOR=True, TYRE=True, PRACTICE=True, PRACTICE_KEEP_CHECK=True, CARRY=True, OWN=True, MODELS="out/trees_final_without_{car}.pkl")


def io_job(a):
    G.GATE_MAX_GAP_S = 15.0
    return G.job(a)


def six_job(a):
    path, kind = a
    G.GATE_MAX_GAP_S = 15.0
    nav.setup(V16)
    G.install_fix_gate()
    if kind == "jumps":
        d, _ = G.corrupt(pd.read_pickle(path), sum(map(ord, os.path.basename(path))))
        path = str(SCRATCH / os.path.basename(path))
        d.to_pickle(path)
    r = pd.DataFrame(nav.job((path, V16)))
    r["kind"], r["gated"] = kind, True
    return r


if __name__ == "__main__":
    SCRATCH.mkdir(parents=True, exist_ok=True)
    drives = pd.read_pickle(config.DRIVES_FILE)
    order = sorted(k for k in drives if k not in I.STATIONARY_DRIVES)
    names = [n for n in I.VALIDATION_DRIVES if n in drives and n not in I.STATIONARY_DRIVES and len(drives[n]) > 2400]
    del drives
    paths = sorted(str(p) for p in (HERE / "out" / "nav_sample").glob("*.pkl") if not p.name.startswith("._"))
    pd.set_option("display.width", 170)
    with ProcessPoolExecutor(5) as pool:
        got = list(pool.map(io_job, [(n, m, order.index(n), k, True) for n in names for m in ("phone", "1hz") for k in ("clean", "jumps")]))
        gated = pd.concat([g[0] for g in got], ignore_index=True)
        base = pd.read_csv(HERE / "out" / "exp31_drop.csv")
        io = pd.concat([base[~base.gated], gated], ignore_index=True)
        io.to_csv(HERE / "out" / "exp31c_io.csv", index=False)
        s = pd.DataFrame([g[1] for g in got])
        print(s.groupby(["mode", "kind"])[["fixes", "dropped", "moved_dropped", "real_dropped"]].sum().to_string())
        for mode in ("phone", "1hz"):
            print(mode); print(G.table(io[(io["mode"] == mode) & (io.method == "6 FULL+map")], ["tunnel_s", "kind", "gated"]).to_string(), flush=True)
        q = io[(io["mode"] == "phone") & (io.method == "6 FULL+map")]
        p = q[~q.gated].merge(q[q.gated], on=["drive", "kind", "start", "tunnel_s"], suffixes=("_o", "_g"))
        print(p.groupby(["kind", "drive"]).apply(lambda g: pd.Series(dict(base=g.error_m_o.sum() / g.distance_m_o.sum() * 100, gate=g.error_m_g.sum() / g.distance_m_g.sum() * 100)), include_groups=False).round(1).to_string(), flush=True)
        six = pd.concat(list(pool.map(six_job, [(p_, k) for p_ in paths for k in ("clean", "jumps")])), ignore_index=True)
    plain = pd.read_csv(HERE / "out" / "exp31b_six.csv")
    six = pd.concat([plain[~plain.gated], six], ignore_index=True)
    six.to_csv(HERE / "out" / "exp31c_six.csv", index=False)
    print("six-phone sample"); print(G.table(six[six.method == "6 FULL+map"], ["tunnel_s", "kind", "gated"]).to_string())
    shutil.rmtree(SCRATCH, ignore_errors=True)
