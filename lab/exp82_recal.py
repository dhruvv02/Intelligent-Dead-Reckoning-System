"""exp82: per-drive recalibration of the trees from practice outages, speed only (distance error over 30/60/120 s from a known speed).

Practice outages (practice.py) correct the trees by one mean error per second since the anchor. On the 7 Nov Xiaomi ride the trees read 96-112
km/h at 53-60 km/h in some losses and were right in others, so one average error pulled correct losses far too low. Arms, all from the same
practice picks (up to 40 anchors in the last 600 s, 120 s each, this drive's GPS only):
  trees          the anchored trees alone
  practice       v16: + mean error per second since the anchor (shrunk n / (n + 10), smoothed 15 s)
  linear         GPS ~ a + b * trees, least squares on all practice seconds, shrunk towards (0, 1) by n / (n + 10) anchors
  linear+        the same, fitted on [trees, seconds since anchor] (lets the error grow with time)
  analog         v17's gated analog on top of practice (tau 0.05, s0 1 m/s, w_max 0.6, 900 s memory)
  linear+analog  the analog on top of linear
usage: python3 lab/exp82_recal.py"""
import glob

import common  # noqa: F401
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as I
from idr.models import load_models

L_MAX, HIST, NP, SHRINK = 120, 600, 40, 10.0
import os
V0_SD = float(os.environ.get("EXP82_V0_SD", 3.0))          # m/s: how alike anchor speeds must be


def analog(F, g, j0, n):
    a = np.arange(j0, j0 - 901, -5)
    a = a[(a >= 0) & np.isfinite(g[a])]
    if len(a) < 20:
        return None, None
    t = j0 + 1 + np.arange(n)
    sd = np.nanstd(F[max(j0 - 1800, 0):j0 + 1], 0) + 1e-6
    D = ((np.nan_to_num(F[t] / sd)[None] - np.nan_to_num(F[a] / sd)[:, None]) ** 2).mean(2)
    Dn = D / (np.median(D, 0, keepdims=True) + 1e-9)
    W = np.exp(-(Dn - Dn.min(0, keepdims=True)) / 0.05)
    W /= W.sum(0, keepdims=True)
    an = (W * g[a][:, None]).sum(0)
    spread = np.sqrt((W * (g[a][:, None] - an) ** 2).sum(0))
    return an, 0.6 * np.exp(-spread)


def run(label, drives, models, per=12, rng=np.random.default_rng(0)):
    out = []
    for name, d in drives:
        ai = I.ai_outputs(d, models)
        F = ai["F"]
        g = d.gps_speed.values[::I.HZ][:len(F)].astype(float)
        tree_of = lambda a, n: models.anchored_change(F, a, a + 1 + np.arange(n), g[a])[0]
        starts = np.arange(HIST + 10, len(F) - L_MAX - 2)
        starts = starts[np.isfinite(g[starts]) & (g[starts] > 2)]
        if not len(starts):
            continue
        for j0 in rng.choice(starts, min(per, len(starts)), replace=False):
            c = np.arange(max(j0 - HIST, 10), j0 - L_MAX - 1)
            c = c[np.isfinite(g[c]) & (g[c] > float(os.environ.get("EXP82_MIN_V", 3.0)))]
            if len(c) < 5:
                continue
            pick = np.random.default_rng(int(j0)).choice(c, min(NP, len(c)), replace=False)
            P = np.array([tree_of(int(a), L_MAX) for a in pick])
            T = np.array([g[int(a) + 1:int(a) + 1 + L_MAX] for a in pick])
            k = len(pick)
            shrink = k / (k + SHRINK)
            gap = pd.Series((T - P).mean(0)).rolling(15, center=True, min_periods=1).mean().values * shrink
            secs = np.tile(np.arange(1, L_MAX + 1), k)
            x, y = P.ravel(), T.ravel()
            A = np.c_[np.ones_like(x), x]
            ab = np.linalg.lstsq(A, y, rcond=None)[0]
            ab = shrink * ab + (1 - shrink) * np.array([0.0, 1.0])
            A2 = np.c_[np.ones_like(x), x, secs]
            ab2 = np.linalg.lstsq(A2, y, rcond=None)[0]
            ab2 = shrink * ab2 + (1 - shrink) * np.array([0.0, 1.0, 0.0])
            tree = tree_of(int(j0), L_MAX)
            v0 = g[j0]
            pick_lo = np.array([max(int(a) - HIST, 10) for a in pick])
            wv = np.exp(-0.5 * ((g[pick.astype(int)] - v0) / V0_SD) ** 2)             # practice-v0: practice from comparable anchor speeds
            k_eff = wv.sum() ** 2 / max((wv ** 2).sum(), 1e-9)
            gap_v0 = pd.Series((wv[:, None] * (T - P)).sum(0) / max(wv.sum(), 1e-9)).rolling(15, center=True, min_periods=1).mean().values * (k_eff / (k_eff + SHRINK))
            truth = g[j0 + 1:j0 + 1 + L_MAX]
            s = np.arange(1, L_MAX + 1)
            arms = {"trees": tree, "practice": np.clip(tree + gap, 0, None), "practice-v0": np.clip(tree + gap_v0, 0, None), "linear": np.clip(ab[0] + ab[1] * tree, 0, None),
                    "linear+": np.clip(ab2[0] + ab2[1] * tree + ab2[2] * s, 0, None)}
            an, w = analog(F, g, int(j0), L_MAX)
            if an is not None:
                arms["analog"] = (1 - w) * arms["practice"] + w * an
                arms["linear+analog"] = (1 - w) * arms["linear"] + w * an
                arms["practice-v0+analog"] = (1 - w) * arms["practice-v0"] + w * an
            for L in (30, 60, 120):
                for arm, v in arms.items():
                    out.append(dict(set=label, drive=name, L=L, arm=arm, err=abs(v[:L].sum() - truth[:L].sum()), dist=truth[:L].sum()))
    return out


if __name__ == "__main__":
    rows = []
    tf, nocomma = load_models(config.OUT / "trees_final.pkl"), load_models(config.HERE / "lab" / "out" / "exp36_hgb.pkl") if (config.HERE / "lab" / "out" / "exp36_hgb.pkl").exists() else None
    for lab, pat in (("7 Nov rides", "rec7_drives"), ("4 Nov rides", "rec_drives")):
        rows += run(lab, [(p, pd.read_pickle(p)) for p in sorted(glob.glob(f"{config.T7}/{pat}/*.pkl"))], tf, per=30)
    io = pd.read_pickle(config.DRIVES_FILE)
    rows += run("IO validation", [(k, d) for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 9000], nocomma or tf, per=12)
    comma = [(p, pd.read_pickle(p)) for p in sorted(glob.glob(f"{config.T7}/comma_drives_c3/*.pkl"))[:20]]
    comma = [(f"{p}__{s}", g.reset_index(drop=True)) for p, d in comma for s, g in d.groupby("session") if len(g) > 9000]
    rows += run("comma c3 (unseen car)", comma, nocomma or tf, per=6)
    D = pd.DataFrame(rows)
    D.to_csv(config.HERE / "lab" / "out" / "exp82_windows.csv", index=False)
    pd.set_option("display.width", 220)
    print(D.groupby(["set", "arm", "L"]).apply(lambda q: 100 * q.err.sum() / q.dist.sum(), include_groups=False).unstack("L").round(2).to_string())
