"""Two sets of speed trees, picked by how the car was moving before the outage.

Trees trained on comma's long highway drives are best at speed but overestimate slow city driving. So when the mean GPS speed
over the last 60 s is below SLOW_BELOW, the outage uses trees trained without comma. GPS from before the outage only.
The stop detector and the self-check always use the fast set.

usage: python3 regime_trees.py OUT.pkl FAST.pkl SLOW.pkl [threshold m/s]
"""
import pickle
import sys

import numpy as np
import pandas as pd

import config  # noqa: F401  sets the import path
import idr_all_in_one_new as legacy

SLOW_BELOW = 10.0                          # m/s, 36 km/h


class RegimeTrees:
    def __init__(self, fast, slow, slow_below=SLOW_BELOW):
        self.fast, self.slow, self.slow_below = fast, slow, slow_below
        self.recent = None

    def __getattr__(self, name):
        if name.startswith("__") or name in ("fast", "slow", "slow_below", "recent"):
            raise AttributeError(name)
        return getattr(self.fast, name)

    def bind_drive(self, drive):
        gps = pd.Series(drive["gps_speed"].values[::legacy.HZ].astype(float))
        self.recent = gps.rolling(60, min_periods=5).mean().values

    def pick(self, start_row):
        if self.recent is None:
            return self.fast
        value = self.recent[min(start_row, len(self.recent) - 1)]
        return self.slow if np.isfinite(value) and value < self.slow_below else self.fast

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        return self.pick(start_row).predict_anchored(F, start_row, v0, n_seconds, relative)

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        return self.pick(start_row).predict_road_speed(F, start_row, t, v0, road_now, road_start, trust, relative)


if __name__ == "__main__":
    import regime_trees                    # so the saved models name this module, not __main__
    fast, slow = (pickle.load(open(p, "rb")) for p in sys.argv[2:4])
    with open(sys.argv[1], "wb") as f:
        pickle.dump(regime_trees.RegimeTrees(fast, slow, float(sys.argv[4]) if len(sys.argv) > 4 else SLOW_BELOW), f)
