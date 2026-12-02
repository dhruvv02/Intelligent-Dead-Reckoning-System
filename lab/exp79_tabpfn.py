"""exp79: in-context speed correction with TabPFN (Hollmann et al., Nature 2025), replacing the hand-made practice-outage correction.

Practice outages (practice.py) already pretend GPS was lost at up to 40 moments of the last 10 minutes and compare the trees with this drive's
GPS; v16 subtracts the mean error per second since the anchor. Here the same practice seconds become a small table, shown to a pretrained
tabular foundation model at the moment of the loss (no training):
  inputs:  the trees' predicted speed change, the anchor speed v0, seconds since the anchor, and 29 principal components of [F(t), F(t) - F(a)]
           fitted on this table (F = the 89 features per second)
  target:  GPS speed - the trees' speed (how wrong the trees are on this car, phone and mount)
For each second of the real loss it predicts the trees' error; speed = trees + predicted error (both paths: anchored and road-aware).
Up to MAX_ROWS practice seconds (random, seeded) as context; TabPFN v2 regressor weights (Prior-Labs/TabPFN-v2-reg), 1 estimator, CPU.
Falls back to v16's practice correction when practice is skipped or too short. install() patches practice.PracticeModels (before exp58).
Past data and the phone's own GPS only."""
import glob
import os

import numpy as np

import practice

MAX_ROWS, N_PC, MIN_PICKS = int(os.environ.get("EXP_TABPFN_ROWS", 1500)), 29, 8
_MODEL_PATH = None


def _weights():
    global _MODEL_PATH
    if _MODEL_PATH is None:
        found = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Prior-Labs--TabPFN-v2-reg/snapshots/*/tabpfn-v2-regressor.ckpt"))
        if found:
            _MODEL_PATH = found[0]
        else:
            from huggingface_hub import hf_hub_download
            _MODEL_PATH = hf_hub_download("Prior-Labs/TabPFN-v2-reg", "tabpfn-v2-regressor.ckpt")
    return _MODEL_PATH


def _rows(F, a, t):
    return np.c_[F[t], F[t] - F[a]]


def install():
    import torch
    torch.set_num_threads(int(os.environ.get("EXP_TABPFN_THREADS", 2)))
    from tabpfn import TabPFNRegressor
    plain_pa, plain_rs = practice.PracticeModels.predict_anchored, practice.PracticeModels.predict_road_speed
    L = practice.LENGTH_S

    def correction(self, F, start):
        """Predicted tree error for seconds 1..L after the anchor, or None (then v16's practice correction is used)."""
        cache = self.__dict__.setdefault("_tabpfn_cache", {})
        if start in cache:
            return cache[start]
        found = None
        if not self.skip(start):
            low, high = max(start - practice.HISTORY_S, 10), min(start, len(F) - 1) - L - 1
            if high > low:
                c = np.arange(low, high)
                c = c[np.isfinite(self.gps[c]) & (self.gps[c] > practice.MIN_SPEED)]
                if len(c) >= MIN_PICKS:
                    pick = np.random.default_rng(start).choice(c, min(practice.N_PRACTICE, len(c)), replace=False)
                    X, y = [], []
                    for a in pick:
                        a = int(a)
                        t = np.arange(a + 1, a + 1 + L)
                        tree = self.models.predict_anchored(F, a, float(self.gps[a]), L)[0]
                        X.append(np.c_[_rows(F, a, t), tree - self.gps[a], np.full(L, self.gps[a]), t - a])
                        y.append(self.gps[t] - tree)
                    X, y = np.nan_to_num(np.vstack(X)), np.concatenate(y)
                    ok = np.isfinite(y)
                    X, y = X[ok], y[ok]
                    if len(y) > MAX_ROWS:
                        keep = np.random.default_rng(start + 1).choice(len(y), MAX_ROWS, replace=False)
                        X, y = X[keep], y[keep]
                    n_f = 2 * F.shape[1]
                    mu, sd = X[:, :n_f].mean(0), X[:, :n_f].std(0) + 1e-6
                    Z = (X[:, :n_f] - mu) / sd
                    _, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
                    P = Vt[:N_PC].T
                    zmean = Z.mean(0)
                    ctx = np.c_[(Z - zmean) @ P, X[:, n_f:]]
                    t = np.arange(start + 1, min(start + 1 + L, len(F)))
                    v0 = float(self.gps[start]) if np.isfinite(self.gps[start]) else 0.0
                    tree = self.models.predict_anchored(F, start, v0, len(t))[0]
                    Q = np.nan_to_num(np.c_[_rows(F, start, t), tree - v0, np.full(len(t), v0), t - start])
                    q = np.c_[((Q[:, :n_f] - mu) / sd - zmean) @ P, Q[:, n_f:]]
                    m = TabPFNRegressor(model_path=_weights(), device="cpu", n_estimators=1, ignore_pretraining_limits=True, random_state=0).fit(ctx, y)
                    found = m.predict(q).astype(float)
        cache[start] = found
        return found

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        c = None if relative else correction(self, F, start_row)
        if c is None:
            return plain_pa(self, F, start_row, v0, n_seconds, relative)
        speed, sigma = self.models.predict_anchored(F, start_row, v0, n_seconds, relative)
        m = min(len(speed), len(c))
        out = speed.copy()
        out[:m] = np.clip(speed[:m] + c[:m], 0, None)
        return out, sigma

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        c = None if relative else correction(self, F, start_row)
        i = t - start_row - 1
        if c is None or not 0 <= i < len(c):
            return plain_rs(self, F, start_row, t, v0, road_now, road_start, trust, relative)
        value = self.models.predict_road_speed(F, start_row, t, v0, road_now, road_start, trust, relative)
        return max(value + trust * float(c[i]), 0.0)

    practice.PracticeModels.predict_anchored, practice.PracticeModels.predict_road_speed = predict_anchored, predict_road_speed
