"""Runs test_sixphone_nav.py with an exp36 variant applied in every worker (the patch is at import, so spawned workers get it too).
Variant from env: EXP36_SIGMA (scale of the speed sigma), EXP36_EPI. usage: EXP36_SIGMA=0.5 python3 lab/exp36_nav.py LABEL [NAME=VALUE ...]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import exp36_variants as V  # noqa: E402

Ens = V.Ens
Mix = V.Mix                                  # exp70 blend models were pickled from exp36_variants run as __main__
import exp34_random_forest as _E34
Forest = _E34.Forest                                # ens models were pickled from exp36_variants run as __main__; workers look here
V.patch(float(os.environ.get("EXP36_SIGMA", 1)), float(os.environ.get("EXP36_EPI", 0)))
import idr.wheel as W  # noqa: E402
for _k in ("SIGMA_TREE", "BETA", "SIGMA_STEP", "GATE"):                 # wheel-tracker settings from env, e.g. EXP_TYRE_SIGMA_TREE=8
    if os.environ.get(f"EXP_TYRE_{_k}"):
        setattr(W.TyreTracker, _k, float(os.environ[f"EXP_TYRE_{_k}"]))
if os.environ.get("EXP_TYRE_ADAPT"):                          # exp42: pick the tracker's trust in the trees by practice, per outage
    import exp42_adaptive_tyre
    exp42_adaptive_tyre.install([float(x) for x in os.environ["EXP_TYRE_ADAPT"].split(",")])
if os.environ.get("EXP_TYRE_ZGATE"):                          # exp46: wheel trust gated by calibration strength
    import exp46_gated_tyre
    exp46_gated_tyre.install(float(os.environ["EXP_TYRE_ZGATE"]))
if os.environ.get("EXP_ROUTE"):                               # navigation mode: the planned route is the road driven (driver follows navigation)
    import idr_all_in_one_new as _L
    import route_prior as _RP
    _RP.install()
    if os.environ.get("EXP_ROUTE_BONUS"):
        _RP.ROUTE_BONUS = float(os.environ["EXP_ROUTE_BONUS"])
    _plain_tunnel = _L.DriveRun.tunnel

    def _tunnel(self, start, n_rows, settings=None):
        if self.road is not None and settings is not None and settings.use_map:
            tx, ty = self.frame.to_xy(self.d["true_lat"].values, self.d["true_lon"].values)
            a, b = max(start - 600, 0), min(start + n_rows + 300, len(tx))
            _RP.set_route(self.road, tx[a:b:5], ty[a:b:5])
        try:
            return _plain_tunnel(self, start, n_rows, settings)
        finally:
            if self.road is not None:
                _RP.set_route(self.road)
    _L.DriveRun.tunnel = _tunnel
if os.environ.get("EXP_K_MIX"):                               # exp50: a share of map guesses gets a wide speed factor, so bends can fix big speed errors
    import idr_all_in_one_new as _L2
    _share, _wide = (float(x) for x in os.environ["EXP_K_MIX"].split(","))
    _plain_init = _L2.MapParticleFilter.__init__

    def _init(self, road, x, y, heading, pos_sd, rng, speed_sd=None, use_heading=True):
        _plain_init(self, road, x, y, heading, pos_sd, rng, speed_sd, use_heading)
        if getattr(self, "k", None) is not None and len(self.k):
            wide = rng.random(len(self.k)) < _share
            self.k[wide] = np.clip(rng.normal(1.0, _wide, int(wide.sum())), 0.3, 2.0)
    _L2.MapParticleFilter.__init__ = _init
if os.environ.get("EXP_SELECTOR_LOG"):                        # exp51: record evidence for a learned map-trust judge
    import exp51_selector
    exp51_selector.install()
if os.environ.get("EXP_ROADHEAD"):                            # exp87: the road map feeds the heading back
    import exp87_road_heading
    exp87_road_heading.install()
if os.environ.get("EXP_HEADING"):                             # exp86: heading from the GPS track at low speed (track | course)
    import exp86_heading
    exp86_heading.install(os.environ["EXP_HEADING"])
if os.environ.get("EXP_TURNS"):                               # exp81: junction turns as fixed points in the map filter
    import exp81_turn_landmarks
    exp81_turn_landmarks.install()
if os.environ.get("EXP_TABPFN"):                              # exp79: TabPFN in-context correction instead of the practice mean (before exp58)
    import exp79_tabpfn
    exp79_tabpfn.install()
if os.environ.get("EXP_ANALOG"):                              # exp58: gated analog speed matching
    import exp58_analog
    exp58_analog.install(*(float(x) for x in os.environ["EXP_ANALOG"].split(",")))
if os.environ.get("EXP_ASTOP"):                               # exp78: analog stop detection (max | override)
    import exp78_analog_stop
    exp78_analog_stop.install(os.environ["EXP_ASTOP"])
import test_sixphone_nav as T  # noqa: E402
if os.environ.get("EXP_ANALOG_BANK"):                         # exp64: tell the analog which drive is running, for its vehicle memory
    import exp58_analog as _A58
    _plain_job = T.job

    def _job(a):
        _A58.CURRENT_KEY = os.path.basename(a[0])[:-4]
        return _plain_job(a)
    T.job = _job

if __name__ == "__main__":
    T.main()
