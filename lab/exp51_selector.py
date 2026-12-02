"""exp51: a learned judge of whether to trust the map at the end of an outage.
install() replaces test_drive in the worker so that, for each outage, it runs FULL (no map) and FULL+map and records at 30/60/120 s:
both end positions' errors and evidence known live: distance between the two estimates, the map filter's heading fit (last 10 s mean and
minimum), its particle spread at the end, map restarts, distance and speed estimated, heading turned. Rows carry method "sel_log"."""
import numpy as np

import idr_all_in_one_new as L

CUR = {"on": False, "fits": [], "spreads": [], "restarts": 0}


def install():
    plain_step, plain_init = L.MapParticleFilter.step, L.MapParticleFilter.__init__

    def step(self, distance, heading):
        est = plain_step(self, distance, heading)
        if CUR["on"]:
            x, y, _ = self.road.locate(self.e, self.s)
            w = self.w / self.w.sum()
            mx, my = float(w @ x), float(w @ y)
            CUR["fits"].append(float(self.fit))
            CUR["spreads"].append(float(np.sqrt(w @ ((x - mx) ** 2 + (y - my) ** 2))))
        return est

    def init(self, *a, **k):
        plain_init(self, *a, **k)
        if CUR["on"]:
            CUR["restarts"] += 1

    L.MapParticleFilter.step, L.MapParticleFilter.__init__ = step, init

    def test_drive(name, drive, models, rng, n_starts, extras=None):
        fixes = L.gps_fix_rows(drive)
        starts = L.pick_tunnel_starts(drive, fixes, rng, n_starts)
        if not starts:
            return [], None
        last_fix = [int(fixes[fixes <= s][-1]) for s in starts]
        run = L.DriveRun(drive, models, L.FilterSettings(), save_at=sorted(set(starts) | set(last_fix)), road_name=name)
        tx, ty = run.frame.to_xy(drive["true_lat"].values, drive["true_lon"].values)
        v_true = drive["true_speed"].values
        longest = max(L.TUNNEL_LENGTHS_S) * L.HZ
        rows = []
        for s in starts:
            xf, yf = run.tunnel(s, longest, L.METHODS[L.FULL])
            CUR.update(on=True, fits=[], spreads=[], restarts=0)
            xm, ym = run.tunnel(s, longest, L.METHODS[L.BEST])
            CUR["on"] = False
            fits, spreads = np.array(CUR["fits"]), np.array(CUR["spreads"])
            for Ls in L.TUNNEL_LENGTHS_S:
                end = s + Ls * L.HZ - 1
                dist = v_true[s:end + 1].sum() / L.HZ
                if dist < 20:
                    continue
                k = min(Ls, len(fits))
                ef = float(np.hypot(xf[Ls * L.HZ - 1] - tx[end], yf[Ls * L.HZ - 1] - ty[end]))
                em = float(np.hypot(xm[Ls * L.HZ - 1] - tx[end], ym[Ls * L.HZ - 1] - ty[end]))
                pathf = np.hypot(np.diff(xf[:Ls * L.HZ]), np.diff(yf[:Ls * L.HZ])).sum()
                head = np.unwrap(np.arctan2(np.diff(xf[:Ls * L.HZ:L.HZ]), np.diff(yf[:Ls * L.HZ:L.HZ]))) if Ls > 2 else np.zeros(1)
                rows.append(dict(drive=name, start=s, tunnel_s=Ls, method="sel_log", distance_m=round(dist, 1), error_m=em, drift_pct=100 * em / dist,
                                 err_full=ef, err_map=em, gap_m=float(np.hypot(xf[Ls * L.HZ - 1] - xm[Ls * L.HZ - 1], yf[Ls * L.HZ - 1] - ym[Ls * L.HZ - 1])),
                                 est_dist=float(pathf), fit_last10=float(fits[max(k - 10, 0):k].mean()) if k else np.nan, fit_min=float(fits[:k].min()) if k else np.nan,
                                 fit_mean=float(fits[:k].mean()) if k else np.nan, spread_end=float(spreads[k - 1]) if k else np.nan,
                                 spread_max=float(spreads[:k].max()) if k else np.nan, restarts=CUR["restarts"], turned=float(np.abs(np.diff(head)).sum()) if len(head) > 1 else 0.0))
        return rows, None

    L.test_drive = test_drive
