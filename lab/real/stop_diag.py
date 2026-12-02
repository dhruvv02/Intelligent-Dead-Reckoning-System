"""7 Nov rides: does the general stop detector see the GPS-confirmed stops, and how fast do the car trees think a stopped car moves?
Also: how well would a stop detector learned from this drive's own earlier GPS (own-stop, as engine_v11) separate stopped from moving?
usage: python3 stop_diag.py DRIVES_DIR"""
import glob, os, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
import numpy as np, pandas as pd
import config
import idr_all_in_one_new as I
from idr.models import load_models
from sklearn.ensemble import HistGradientBoostingClassifier as HGC

models = load_models(config.OUT / "trees_final.pkl")
rows = []
for p in sorted(glob.glob(sys.argv[1] + "/*.pkl")):
    d = pd.read_pickle(p)
    ai = I.ai_outputs(d, models)
    v = d.gps_speed.values[::I.HZ][:len(ai["p_stop"])]
    ps, sp, F = ai["p_stop"][:len(v)], ai["speed"][:len(v)], ai["F"][:len(v)]
    stopped, moving = v < 0.5, v > 3
    half = len(v) // 2                                  # own-stop: learn on the first half of the drive, test on the second
    tr, te = np.arange(len(v)) < half, np.arange(len(v)) >= half
    own = None
    if (stopped & tr).sum() >= 20 and (moving & tr).sum() >= 60:
        m = HGC(max_iter=40, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=5, l2_regularization=1.0, class_weight="balanced", random_state=0)
        m.fit(np.r_[F[stopped & tr], F[moving & tr]], np.r_[np.ones((stopped & tr).sum()), np.zeros((moving & tr).sum())])
        own = m.predict_proba(F)[:, 1]
    r = dict(drive=os.path.basename(p)[12:31], stopped_s=int(stopped.sum()), moving_s=int(moving.sum()),
             general_catches=f"{100 * (ps[stopped] > 0.7).mean():.0f}%", general_false=f"{100 * (ps[moving] > 0.7).mean():.1f}%",
             trees_kmh_when_stopped=round(3.6 * sp[stopped].mean(), 1), trees_kmh_moving_err=round(3.6 * np.abs(sp[moving] - v[moving]).mean(), 1))
    if own is not None:
        r.update(own_catches_2nd_half=f"{100 * (own[stopped & te] > 0.7).mean():.0f}%", own_false_2nd_half=f"{100 * (own[moving & te] > 0.7).mean():.1f}%")
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string())

# Phone-friendly own-stop variants on the long ride, tested every 10 s in its second half with only the past 900 s of GPS (live conditions):
#   analog: the analog weights of v17 (tau 0.05, features standardised on the past), stop probability = weight on analogs whose GPS speed < 0.5 m/s
#   logistic: logistic regression on the standardised features of the past 900 s (stopped vs moving)
from sklearn.linear_model import LogisticRegression
p = sorted(glob.glob(sys.argv[1] + "/*18-53-56*.pkl"))[0]
d = pd.read_pickle(p); ai = I.ai_outputs(d, models)
v = d.gps_speed.values[::I.HZ][:len(ai["p_stop"])]; F = ai["F"][:len(v)]
res = {k: [] for k in ("analog", "logistic", "boosted")}
truth = []
for t in range(len(v) // 2, len(v), 10):
    a = np.arange(t - 1, max(t - 901, 0), -5)
    sd = np.nanstd(F[max(t - 1800, 0):t], 0) + 1e-6
    Fa, Ft = np.nan_to_num(F[a] / sd), np.nan_to_num(F[t] / sd)
    D = ((Fa - Ft) ** 2).mean(1); Dn = D / (np.median(D) + 1e-9); W = np.exp(-(Dn - Dn.min()) / 0.05); W /= W.sum()
    res["analog"].append(float((W * (v[a] < 0.5)).sum()))
    past = np.arange(max(t - 900, 0), t); st, mv = past[v[past] < 0.5], past[v[past] > 3]
    if len(st) >= 20 and len(mv) >= 60:
        X = np.nan_to_num(np.r_[F[st], F[mv]] / sd); y = np.r_[np.ones(len(st)), np.zeros(len(mv))]
        res["logistic"].append(float(LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(X, y).predict_proba(Ft[None])[0, 1]))
        res["boosted"].append(float(HGC(max_iter=40, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=5, l2_regularization=1.0, class_weight="balanced", random_state=0).fit(np.r_[F[st], F[mv]], y).predict_proba(F[t][None])[0, 1]))
    else:
        res["logistic"].append(np.nan); res["boosted"].append(np.nan)
    truth.append(v[t])
truth = np.array(truth)
for k, p_ in res.items():
    p_ = np.array(p_); ok = np.isfinite(p_)
    s, m_ = (truth < 0.5) & ok, (truth > 3) & ok
    print(f"{k:9s} catches {100 * (p_[s] > 0.7).mean():.0f}% of stopped, false alarm {100 * (p_[m_] > 0.7).mean():.1f}% of moving ({s.sum()} stopped, {m_.sum()} moving tests)")
