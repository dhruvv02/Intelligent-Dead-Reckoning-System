"""exp39: what goes wrong in the worst outages? Reruns chosen outages of development data (comma chunks 3-4) with the frozen settings
and logs, per second: the filter's speed, the speed fed to it by the AI and its sigma, stop probability, the speed source chosen, against true speed.
usage: python3 lab/exp39_diag.py RESULTS.csv DRIVES_DIR MAPS_DIR MODELS.pkl [N_WORST]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import pandas as pd

res, drives_dir, maps_dir, models_path = sys.argv[1:5]
n_worst = int(sys.argv[5]) if len(sys.argv) > 5 else 8
os.environ["NAV_DRIVES"], os.environ["NAV_MAPS"] = drives_dir, maps_dir
import test_sixphone_nav as T  # noqa: E402
import idr_all_in_one_new as L  # noqa: E402

R = pd.read_csv(res)
q = R[(R.method == "6 FULL+map") & (R.tunnel_s == 60)].sort_values("error_m", ascending=False).head(n_worst)
LOG = []
cur = {}
plain_step, plain_choice, plain_ai = L.DriveRun.step, L.DriveRun.speed_choice, L.VehicleFilter.update_ai


def step(self, f, g, c, i, offset=0.0, tunnel_ai=None, in_outage=False, road_bearing=None):
    out = plain_step(self, f, g, c, i, offset, tunnel_ai, in_outage, road_bearing)
    if in_outage and i % L.HZ == 0 and cur.get("on"):
        j = i // L.HZ
        ai = sig = np.nan
        if tunnel_ai is not None:
            j0, sp, sg = tunnel_ai
            k = j - j0
            if 0 <= k < len(sp):
                ai, sig = float(sp[k]), float(sg[k])
        LOG.append(dict(**cur["key"], row=i, filter_v=float(f.s[3]), ai_v=ai, ai_sigma=sig, true_v=float(self.d["true_speed"].values[i]), p_stop=cur.get("p_stop", np.nan), source=cur.get("source")))
    return out


def choice(self, row, seed=0, n_pairs=300):
    s = plain_choice(self, row, seed, n_pairs)
    cur["source"] = f"{s[0]}:{s[1]:.2f}"
    return s


def update_ai(self, speed, sigma, p_stop, bump):
    cur["p_stop"] = float(p_stop)
    return plain_ai(self, speed, sigma, p_stop, bump)


L.DriveRun.step, L.DriveRun.speed_choice, L.VehicleFilter.update_ai = step, choice, update_ai
over = {k: True for k in ("V11", "OWNSTOP", "ANCHOR", "TYRE", "PRACTICE", "PRACTICE_KEEP_CHECK", "CARRY")}
over["MODELS"] = models_path
for drive, g in q.groupby("drive"):
    starts = sorted(g.start.astype(int).tolist())
    L.pick_tunnel_starts = lambda drive_, fixes, rng, n, starts=starts: starts
    plain_methods = dict(L.METHODS)
    path = next(p for p in os.listdir(drives_dir) if p.startswith(drive))
    orig_tunnel = L.DriveRun.tunnel

    def tunnel(self, start, n_rows, settings=None):
        cur["on"] = settings is not None and settings is plain_methods.get(L.BEST)
        cur["key"] = dict(drive=drive, start=start)
        try:
            return orig_tunnel(self, start, n_rows, settings)
        finally:
            cur["on"] = False
    L.DriveRun.tunnel = tunnel
    T.job((f"{drives_dir}/{path}", over))
    L.DriveRun.tunnel = orig_tunnel
D = pd.DataFrame(LOG)
D.to_csv(os.path.join(HERE, "out", "exp39_" + os.path.basename(res)), index=False)
for (dr, st), g in D.groupby(["drive", "start"]):
    g = g.head(60)
    e = q[(q.drive == dr) & (q.start == st)].error_m.values
    print(f"{dr[-30:]} start {st}: error {e[0] if len(e) else np.nan:.0f} m | true {g.true_v.mean():.1f} m/s, filter {g.filter_v.mean():.1f}, AI {g.ai_v.mean():.1f} (sigma {g.ai_sigma.mean():.1f}), p_stop>0.7 in {int((g.p_stop > 0.7).sum())} s, source {g.source.iloc[0]}, filter min {g.filter_v.min():.1f}")
