"""exp42: the wheel tracker picks how much to trust the trees on each outage, by practising on its own recent GPS (past only).
Before an outage at second s, up to N practice windows of L seconds in the last H seconds (moving at GATE or more) are replayed with each
candidate SIGMA_TREE; the candidate with the smaller total distance error against GPS speed is used for this outage.
Install with install(candidates) before the run; the test wrapper does it when EXP_TYRE_ADAPT is set (e.g. "4,8")."""
import numpy as np

import tyre

N, L, H = 8, 60, 600


def _distance_error(tracker, models, F, gps, sd, picks):
    plain = tracker.SIGMA_TREE
    tracker.SIGMA_TREE = sd
    err = dist = 0.0
    try:
        for a in picks:
            tree, _ = models.predict_anchored(F, int(a), float(gps[a]), L)
            st = tracker.start(int(a), float(gps[a]))
            p = np.array([tracker.step(st, int(a) + 1 + i, s) for i, s in enumerate(tree)])
            true = gps[a + 1:a + 1 + len(p)]
            err += abs(p.sum() - true.sum())
            dist += true.sum()
    finally:
        tracker.SIGMA_TREE = plain
    return err / max(dist, 1.0)


def install(candidates):
    plain_pa, plain_rs = tyre.TyreModels.predict_anchored, tyre.TyreModels.predict_road_speed

    def choose(self, F, start_row):
        cache = self.__dict__.setdefault("_sd_cache", {})
        if start_row in cache:
            return cache[start_row]
        gps = getattr(self.models, "gps", None)                 # PracticeModels keeps GPS speed per second
        best = candidates[0]
        if gps is not None and self.tracker.ratio(start_row) is not None:
            lo, hi = max(start_row - H, 30), start_row - L - 1
            c = np.arange(lo, hi) if hi > lo else np.array([], int)
            c = c[(gps[c] >= self.tracker.GATE) & np.isfinite(gps[c])] if len(c) else c
            if len(c) >= 3:
                picks = np.random.default_rng(start_row).choice(c, min(N, len(c)), replace=False)
                scores = {sd: _distance_error(self.tracker, self.models, F, gps, sd, picks) for sd in candidates}
                best = min(scores, key=scores.get)
        cache[start_row] = best
        return best

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        self.tracker.SIGMA_TREE = choose(self, F, start_row)
        return plain_pa(self, F, start_row, v0, n_seconds, relative)

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        self.tracker.SIGMA_TREE = choose(self, F, start_row)
        return plain_rs(self, F, start_row, t, v0, road_now, road_start, trust, relative)

    tyre.TyreModels.predict_anchored, tyre.TyreModels.predict_road_speed = predict_anchored, predict_road_speed
