"""exp85: our speed estimation scored with the published protocols, on public data our trees never saw.

DVSE (arXiv 2505.18490, private 200 h crowdsourced data, no code): per-second speed error and distance error integrated over 30 s and 60 s windows,
mean and 80th percentile; DVSE's own numbers (trajectory split): 30 s speed 1.78 / 2.76 m/s, distance 20.04 / 31.83 m; 60 s speed 2.35 / 3.62 m/s,
distance 50.84 / 83.65 m (DeepTrack 58.56 m, DeepVIP 102.93 m, AI-IMU 144.06 m at 60 s). DVSE needs no starting speed.
CarSpeedNet (arXiv 2401.07468, private 13 h, same car in train and test): per-sample speed MAE 0.72 m/s (4 s window), RMSE 1.8 m/s.

Our arms: absolute speed model (no starting speed, as DVSE), anchored trees from the last GPS speed, + practice outages, + v17 analog.
Windows: every 20 s where GPS speed > 2 m/s, with at least 600 s of history (practice and analog need it). Trees: exp36_hgb (IO-VNBD + six-phone,
never comma, GSDC or our rides) for the public sets; trees_final (never our rides) for our rides.
usage: python3 lab/exp85_paper_protocols.py"""
import glob

import common  # noqa: F401
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as I
from idr.models import load_models
import exp82_recal as R

STEP, HIST, L_MAX = 20, 600, 60


def windows(label, drives, models):
    out = []
    for name, d in drives:
        ai = I.ai_outputs(d, models)
        F, absolute = ai["F"], ai["speed"]
        g = d.gps_speed.values[::I.HZ][:len(F)].astype(float)
        truth_all = d.true_speed.values[::I.HZ][:len(F)].astype(float) if "true_speed" in d else g
        for j0 in range(HIST + 10, len(F) - L_MAX - 2, STEP):
            if not (np.isfinite(g[j0]) and g[j0] > 2):
                continue
            t = j0 + 1 + np.arange(L_MAX)
            truth = truth_all[t]
            if not np.isfinite(truth).all():
                continue
            tree = models.anchored_change(F, j0, t, g[j0])[0]
            c = np.arange(max(j0 - HIST, 10), j0 - 121)
            c = c[np.isfinite(g[c]) & (g[c] > 3)]
            arms = {"absolute model (no start speed)": np.clip(absolute[t], 0, None), "anchored trees": tree}
            if len(c) >= 5:
                pick = np.random.default_rng(j0).choice(c, min(40, len(c)), replace=False)
                P = np.array([models.anchored_change(F, int(a), int(a) + 1 + np.arange(120), g[int(a)])[0] for a in pick])
                T = np.array([g[int(a) + 1:int(a) + 121] for a in pick])
                gap = pd.Series((T - P).mean(0)).rolling(15, center=True, min_periods=1).mean().values * len(pick) / (len(pick) + 10)
                arms["+ practice (v16)"] = np.clip(tree + gap[:L_MAX], 0, None)
                an, w = R.analog(F, g, j0, L_MAX)
                if an is not None:
                    arms["+ analog (v17)"] = (1 - w) * arms["+ practice (v16)"] + w * an
            for arm, v in arms.items():
                for L in (30, 60):
                    e = np.abs(v[:L] - truth[:L])
                    out.append(dict(set=label, arm=arm, L=L, speed_mae=e.mean(), speed_p80=np.percentile(e, 80), speed_sq=(e ** 2).mean(),
                                    dist_err=abs(v[:L].sum() - truth[:L].sum()), dist=truth[:L].sum()))
    return out


if __name__ == "__main__":
    nocomma = load_models(config.HERE / "lab" / "out" / "exp36_hgb.pkl")
    final = load_models(config.OUT / "trees_final.pkl")
    rows = []
    io = pd.read_pickle(config.DRIVES_FILE)
    rows += windows("IO-VNBD validation (UK)", [(k, d) for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 9000], nocomma)
    comma = []
    for p in sorted(glob.glob(f"{config.T7}/comma_drives_c3/*.pkl")) + sorted(glob.glob(f"{config.T7}/comma_drives_c4/*.pkl")):
        d = pd.read_pickle(p)
        comma += [(f"{p}__{s}", g.reset_index(drop=True)) for s, g in d.groupby("session") if len(g) > 9000]
    rows += windows("comma c3-c4 (unseen car, USA)", comma[:40], nocomma)
    gsdc = [(p, pd.read_pickle(p)) for p in sorted(glob.glob(f"{config.T7}/gsdc_drives/*.pkl"))]
    rows += windows("GSDC 2023 (15 phones, USA)", [(n, d) for n, d in gsdc if len(d) > 9000], nocomma)
    rides = [(p, pd.read_pickle(p)) for p in sorted(glob.glob(f"{config.T7}/rec7_drives/*.pkl")) + sorted(glob.glob(f"{config.T7}/rec_drives/*.pkl"))]
    rows += windows("our rides (India)", [(n, d) for n, d in rides if len(d) > 7000], final)
    D = pd.DataFrame(rows)
    D.to_csv(config.HERE / "lab" / "out" / "exp85_windows.csv", index=False)
    f = lambda q: pd.Series(dict(windows=len(q), speed_mae=q.speed_mae.mean(), speed_p80=q.speed_p80.mean(), speed_rmse=np.sqrt(q.speed_sq.mean()),
                                 dist_mae_m=q.dist_err.mean(), dist_p80_m=q.dist_err.quantile(0.8), dist_pct=100 * q.dist_err.sum() / q.dist.sum()))
    pd.set_option("display.width", 220)
    print(D.groupby(["set", "L", "arm"]).apply(f, include_groups=False).round(2).to_string())
