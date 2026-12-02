"""exp58: Gated Analog Speed Matching, in the full system.

Before an outage, every STEP seconds of the last HISTORY seconds of this drive's own GPS is an "analog": a moment with known sensor features
and a known GPS speed. For each second of the outage, the analogs whose features (standardised on this drive's recent data) look most like
now are weighted by exp(-(D - D_min) / tau), where D is the mean squared feature difference normalised by its median over the analogs.
The analog speed is their weighted GPS speed; its spread says whether the matches agree. The trees' speed (after practice correction) is
blended with it, more strongly when the matches agree:  w = W_MAX * exp(-spread / S0),  v = (1 - w) v_trees + w v_analog.
Past data only, phone sensors and phone GPS only, no retraining. Applied after practice outages (practice.PracticeModels), so it reaches both
the anchored speeds and the map filter's per-second road-aware speeds.
install(tau, s0, w_max) patches PracticeModels; the test wrappers call it when EXP_ANALOG="tau,s0,w_max" is set."""
import numpy as np

import practice

import os

HISTORY, STEP, MIN_ANALOGS, SD_WINDOW = int(os.environ.get("EXP_ANALOG_HISTORY", 540)), int(os.environ.get("EXP_ANALOG_STEP", 5)), 20, 1800
VIB_ONLY = os.environ.get("EXP_ANALOG_VIB") == "1"           # match on vibration features only (no rotation or turn features)
METRIC = os.environ.get("EXP_ANALOG_METRIC", "")              # "pls6" / "pls10": match in the speed-predictive PLS subspace (supervised metric)
FUSE = os.environ.get("EXP_ANALOG_FUSE", "")                  # "ivw": inverse-variance fusion with the trees' sigma, capped at w_max
SMOOTH = int(os.environ.get("EXP_ANALOG_SMOOTH", 0))          # trailing mean of the analog speed over this many seconds (causal)
FLOOR = float(os.environ.get("EXP_ANALOG_FLOOR", 0.5))        # m/s: least analog sigma
MODE = os.environ.get("EXP_ANALOG_MODE", "")                  # "smap": locally weighted linear map (Sugihara 1994); "resid": analog of the speed model's error (Analog Ensemble)
THETA = float(os.environ.get("EXP_ANALOG_THETA", 2.0))        # S-map localisation: weights exp(-theta d / mean d)
RIDGE = float(os.environ.get("EXP_ANALOG_RIDGE", 1.0))        # ridge for the S-map fit
LAGS = [int(x) for x in os.environ.get("EXP_ANALOG_LAGS", "0").split(",")]   # time-window metric: distance averaged over these lags (s, past only)
_PLS = {}
BANK_DIR = os.environ.get("EXP_ANALOG_BANK", "")             # exp64: lifelong memory, this vehicle's earlier drives (lab/exp64_bank.py)
BANK_MAX = int(os.environ.get("EXP_ANALOG_BANK_MAX", 3000))
CURRENT_KEY = None
ONLY_SLOW = float(os.environ["EXP_ANALOG_ONLY_SLOW"]) if os.environ.get("EXP_ANALOG_ONLY_SLOW") else None   # v17.1: analog only when the memory's median GPS speed is below this (m/s)
ADAPT = [float(x) for x in os.environ["EXP_ANALOG_ADAPT"].split(",")] if os.environ.get("EXP_ANALOG_ADAPT") else None   # v17.2 self-tuned gate: gate scales to try
ADAPT_L, ADAPT_BACK, ADAPT_EVERY, ADAPT_MIN = 60, 600, 10, 8   # practice losses of 60 s, from the last 600 s, one every 10 s, at least 8 or the gate stays as is
SLOW = [float(x) for x in os.environ["EXP_ANALOG_SLOW"].split(",")] if os.environ.get("EXP_ANALOG_SLOW") else None   # "v_slow,w_max,s0": city regime                                            # set by the test wrapper before each drive
_BANK = {}


def _date(key):
    import re
    m = re.search(r"(\d{4}-\d{2}-\d{2}--\d{2}-\d{2}-\d{2})", key)
    return m.group(1) if m else ""


def _bank_rows():
    """This vehicle's earlier drives (by date in the name), excluding the current drive, as (F, g); None without a bank."""
    if not BANK_DIR or CURRENT_KEY is None:
        return None
    if CURRENT_KEY in _BANK:
        return _BANK[CURRENT_KEY]
    import glob
    vehicle, now = CURRENT_KEY.split("__")[0], _date(CURRENT_KEY)
    Fs, gs = [], []
    for f in sorted(glob.glob(os.path.join(BANK_DIR, vehicle + "__*.npz"))):
        k = os.path.basename(f)[:-4]
        if k == CURRENT_KEY or not (_date(k) < now):
            continue
        z = np.load(f)
        Fs.append(z["F"]); gs.append(z["g"])
    got = None
    if Fs:
        F, g = np.vstack(Fs), np.concatenate(gs)
        if len(g) > BANK_MAX:
            pick = np.random.default_rng(0).choice(len(g), BANK_MAX, replace=False)
            F, g = F[pick], g[pick]
        got = (F, g)
    _BANK[CURRENT_KEY] = got
    return got


def _project(F):
    """Features -> PLS components fitted on the training data (lab/out/<metric>.npz)."""
    if METRIC not in _PLS:
        z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"{METRIC}.npz"))
        _PLS[METRIC] = (z["mu"], z["sd"], z["W"])
    mu, sd, W = _PLS[METRIC]
    return np.nan_to_num((np.where(np.isfinite(F), F, np.nan) - mu) / sd) @ W


def _columns(self):
    """Indices of the feature columns used for matching."""
    if "_analog_cols" not in self.__dict__:
        names = list(getattr(self.models, "columns", []) or [])
        if VIB_ONLY and names:
            keep = [i for i, c in enumerate(names) if c.startswith(("vert_", "horiz_"))]
        else:
            keep = None
        self.__dict__["_analog_cols"] = keep
    return self.__dict__["_analog_cols"]


def install(tau=0.05, s0=1.0, w_max=0.6):
    plain_pa, plain_rs = practice.PracticeModels.predict_anchored, practice.PracticeModels.predict_road_speed

    def analog(self, F, start_row, n):
        cache = self.__dict__.setdefault("_analog_cache", {})
        key = (start_row, n)
        if key in cache:
            return cache[key]
        if ADAPT is not None:                                                        # v17.2: gate scale tuned on practice losses
            got = core(self, F, start_row, n)
            found = None
            if got is not None:
                an, spread = got
                found = (an, np.minimum(adapt_scale(self, F, start_row) * w_max * np.exp(-spread / s0), 0.95))
            cache[key] = found
            return found
        found = None
        a = np.arange(start_row, start_row - HISTORY - 1, -STEP)
        a = a[(a >= 0) & (a < len(self.gps))]
        a = a[np.isfinite(self.gps[a])]
        n = min(n, len(F) - 1 - start_row)
        if ONLY_SLOW is not None and len(a) and np.nanmedian(self.gps[a]) >= ONLY_SLOW:
            a = a[:0]                                                                # fast driving: leave the trees alone
        if len(a) >= MIN_ANALOGS and n > 0:
            t = start_row + 1 + np.arange(n)
            self.__dict__["_analog_F"] = F
            cols = _columns(self)
            if METRIC:
                F = _project(F)
            elif cols:
                F = F[:, cols]
            past = F[max(start_row - SD_WINDOW, 0):start_row + 1]
            sd = np.nanstd(past, 0) + 1e-6
            Fs = np.nan_to_num(F / sd)
            D = np.zeros((len(a), len(t)))
            for lag in LAGS:                                                         # time-window metric, past only
                D += ((Fs[np.maximum(t - lag, 0)][None, :, :] - Fs[np.maximum(a - lag, 0)][:, None, :]) ** 2).mean(2)
            D /= len(LAGS)
            g = self.gps[a][:, None]
            bank = _bank_rows() if not METRIC and not _columns(self) else None
            if bank is not None:                                                     # lifelong memory: earlier drives of this vehicle
                Fb = np.nan_to_num(bank[0] / sd)
                Db = np.stack([((Fs[t] - fb) ** 2).mean(1) for fb in Fb]) if len(Fb) < 400 else ((Fs[t][None, :, :] - Fb[:, None, :]) ** 2).mean(2)
                D = np.vstack([D, Db])
                g = np.vstack([g, bank[1][:, None]])
            Dn = D / (np.median(D, axis=0, keepdims=True) + 1e-9)
            if MODE == "smap":
                W = np.exp(-THETA * D / (D.mean(0, keepdims=True) + 1e-9))
                W /= W.sum(0, keepdims=True)
                Phi_a = np.c_[np.ones(len(a)), Fs[a]]
                Phi_t = np.c_[np.ones(len(t)), Fs[t]]
                an = np.empty(len(t)); res = np.empty(len(t))
                lam = RIDGE * np.eye(Phi_a.shape[1]); lam[0, 0] = 0.0
                for j in range(len(t)):
                    w = W[:, j]
                    A_ = Phi_a.T @ (Phi_a * w[:, None]) + lam
                    coef = np.linalg.solve(A_, Phi_a.T @ (w * g[:, 0]))
                    an[j] = Phi_t[j] @ coef
                    res[j] = np.sqrt(w @ (g[:, 0] - Phi_a @ coef) ** 2)
                an = np.clip(an, 0, None)
                spread = res
            else:
                W = np.exp(-(Dn - Dn.min(0, keepdims=True)) / tau)
                W /= W.sum(0, keepdims=True)
                if MODE == "resid":
                    speed_model = getattr(self.models, "speed", None)
                    Fraw = self.__dict__["_analog_F"]
                    abs_a, abs_t = speed_model.predict(Fraw[a]), speed_model.predict(Fraw[t])
                    an = np.clip(abs_t + (W * (g - abs_a[:, None])).sum(0), 0, None)
                    g = (g - abs_a[:, None]) + abs_t[None, :]          # for the spread below: residual-corrected analog speeds
                else:
                    an = (W * g).sum(0)
            if MODE != "smap":
                spread = np.sqrt((W * (g - an) ** 2).sum(0))
            if SMOOTH > 1:
                an = np.convolve(np.r_[np.full(SMOOTH - 1, an[0]), an], np.ones(SMOOTH) / SMOOTH, "valid")
            if FUSE == "ivw":
                n_eff = 1.0 / (W ** 2).sum(0)
                sig_a2 = spread ** 2 / n_eff + FLOOR ** 2
                sig_t = self.__dict__.get("_analog_sigma", {}).get(start_row)
                sig_t2 = (np.asarray(sig_t[:len(an)]) if sig_t is not None and len(sig_t) >= len(an) else np.full(len(an), 3.0)) ** 2
                found = (an, np.minimum(sig_t2 / (sig_t2 + sig_a2), w_max))
            else:
                wm, s0_ = w_max, s0
                if SLOW is not None and np.nanmedian(self.gps[a]) < SLOW[0]:     # slow driving: trust the analog more
                    wm, s0_ = SLOW[1], SLOW[2]
                found = (an, wm * np.exp(-spread / s0_))
        cache[key] = found
        return found

    def core(self, F, start_row, n):
        """Analog speed and spread for seconds start_row+1.. (plain mode), from the analogs up to start_row; None with too few."""
        a = np.arange(start_row, start_row - HISTORY - 1, -STEP)
        a = a[(a >= 0) & (a < len(self.gps))]
        a = a[np.isfinite(self.gps[a])]
        n = min(n, len(F) - 1 - start_row)
        if len(a) < MIN_ANALOGS or n <= 0:
            return None
        t = start_row + 1 + np.arange(n)
        sd = np.nanstd(F[max(start_row - SD_WINDOW, 0):start_row + 1], 0) + 1e-6
        Fs_t, Fs_a = np.nan_to_num(F[t] / sd), np.nan_to_num(F[a] / sd)
        D = ((Fs_t[None, :, :] - Fs_a[:, None, :]) ** 2).mean(2)
        Dn = D / (np.median(D, axis=0, keepdims=True) + 1e-9)
        W = np.exp(-(Dn - Dn.min(0, keepdims=True)) / tau)
        W /= W.sum(0, keepdims=True)
        g = self.gps[a][:, None]
        an = (W * g).sum(0)
        return an, np.sqrt((W * (g - an) ** 2).sum(0))

    def adapt_scale(self, F, start_row):
        """Practice losses over the last ADAPT_BACK s: the gate scale (from ADAPT) whose blend of the plain models and the analog had the least
        total distance error against this drive's GPS. 1 (the v17 gate) with too little practice. Past data only."""
        memo = self.__dict__.setdefault("_adapt_scale", {})
        if start_row in memo:
            return memo[start_row]
        picks = [p for p in range(start_row - ADAPT_L - 1, max(start_row - ADAPT_BACK, 0), -ADAPT_EVERY)
                 if p < len(self.gps) and np.isfinite(self.gps[p]) and self.gps[p] > 3 and np.isfinite(self.gps[p + 1:p + 1 + ADAPT_L]).all()]
        errs = np.zeros(len(ADAPT))
        used = 0
        for p in picks:
            got = core(self, F, p, ADAPT_L)
            if got is None:
                continue
            an, spread = got
            tree = self.models.predict_anchored(F, p, float(self.gps[p]), ADAPT_L, False)[0][:len(an)]   # the plain models (no practice), for speed
            real = self.gps[p + 1:p + 1 + len(an)].sum()
            for k, sc in enumerate(ADAPT):
                w = np.minimum(sc * w_max * np.exp(-spread / s0), 0.95)
                errs[k] += abs(((1 - w) * tree + w * an).sum() - real)
            used += 1
        best = float(ADAPT[int(np.argmin(errs))]) if used >= ADAPT_MIN else 1.0
        memo[start_row] = best
        return best

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        speed, sigma = plain_pa(self, F, start_row, v0, n_seconds, relative)
        if relative:
            return speed, sigma
        self.__dict__.setdefault("_analog_sigma", {})[start_row] = np.asarray(sigma)
        got = analog(self, F, start_row, len(speed))
        if got is None:
            return speed, sigma
        an, w = got
        m = min(len(speed), len(an))
        out = speed.copy()
        out[:m] = (1 - w[:m]) * speed[:m] + w[:m] * an[:m]
        return out, sigma

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        value = plain_rs(self, F, start_row, t, v0, road_now, road_start, trust, relative)
        if relative:
            return value
        got = analog(self, F, start_row, 121)
        i = t - start_row - 1
        if got is None or not 0 <= i < len(got[0]):
            return value
        return float((1 - got[1][i]) * value + got[1][i] * got[0][i])

    practice.PracticeModels.predict_anchored, practice.PracticeModels.predict_road_speed = predict_anchored, predict_road_speed
