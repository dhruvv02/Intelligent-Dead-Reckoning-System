"""exp69: speed-estimator benchmark, one protocol for every family the owner listed.
Task: anchored speed. From the last GPS speed v0 at anchor a, predict the speed change at each second t after it (1..120 s).
Train: IO-VNBD training drives + six-phone (3 phones per drive), as exp40. Test: IO-VNBD validation (same country) and comma chunks 3-4
(a car, phone and country never seen). Score: distance error over 30/60/120 s from a known speed, speed error, size, prediction time.

Inputs, kept equal in information:
  tabular models (HGB, XGBoost, Random Forest, SVR, Ridge): [F(t), F(t) - F(a), v0, t - a], 180 values (F = the 89 per-second features)
  sequence models (LSTM, GRU, 1D CNN, TCN, CNN-LSTM, Transformer): the last W = 20 s of F as a sequence, plus [F(a), v0, (t - a)/120]
usage: python3 lab/exp69_speed_zoo.py [arm ...]"""
import glob
import os
import pickle
import sys
import time

import common
import numpy as np
import pandas as pd
TABULAR_ONLY = os.environ.get("ZOO_TABULAR") == "1"        # torch and xgboost each load their own OpenMP; one process for each family
if not TABULAR_ONLY:
    import torch
    from torch import nn

import config
import idr_all_in_one_new as I
import exp40_forward as X

W = 20
DEV = None if TABULAR_ONLY else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
OUT = common.HERE + "/out"


def data():
    io = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
    train = {k: d for k, d in io.items() if k not in I.VALIDATION_DRIVES}
    val = {k: d for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    six = {os.path.basename(p)[:-4]: pd.read_pickle(p) for p in sorted(glob.glob(f"{config.T7}/drives10hz/[!.]*.pkl")) if os.path.basename(p)[:-4].split("__")[3] in ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11")}
    for k, d in six.items():
        six[k] = d[["ax", "ay", "az", "gx", "gy", "gz", "true_speed"]].assign(true_speed=lambda q: q.true_speed.interpolate(limit=30).fillna(0))
    comma = {os.path.basename(p)[:-4]: pd.read_pickle(p) for k in (3, 4) for p in sorted(glob.glob(f"{config.T7}/comma_drives_c{k}/[!.]*.pkl"))}
    comma = {f"{k}__{s}": g.reset_index(drop=True) for k, d in comma.items() for s, g in d.groupby("session") if len(g) > 3000}
    return X.build({**train, **six}), X.build(val), X.build(comma)


def standardise(rows, mu=None, sd=None):
    if mu is None:
        A = np.vstack([f.values for _, f, _, _ in rows]).astype(np.float64)
        A[~np.isfinite(A)] = np.nan
        mu, sd = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-6
    out = []
    for name, f, e, v in rows:
        Z = (f.values.astype(np.float64) - mu) / sd
        Z[~np.isfinite(Z)] = 0.0
        out.append((name, Z.astype(np.float32), v.astype(np.float32)))
    return out, mu, sd


def train_index(rows, rng, per=2):
    idx = []
    for i, (_, Z, v) in enumerate(rows):
        if len(Z) < I.ANCHOR_MAX_S + 20:
            continue
        t = np.repeat(np.arange(I.ANCHOR_MAX_S + 10, len(Z)), per)
        a = t - rng.integers(1, I.ANCHOR_MAX_S + 1, len(t))
        idx.append(np.c_[np.full(len(t), i), t, a])
    return np.vstack(idx)


def test_windows(rows, rng, per=20):
    win = []
    for i, (_, Z, v) in enumerate(rows):
        for L in (30, 60, 120):
            st = np.flatnonzero(v[:len(v) - L - 1] > 3)
            st = st[st >= W]
            for a in rng.choice(st, min(per, len(st)), replace=False) if len(st) else []:
                win.append((i, int(a), L))
    return win


def tab(rows, idx):
    """Tabular inputs for index rows (drive, t, a)."""
    Xs = np.empty((len(idx), 2 * rows[0][1].shape[1] + 2), np.float32)
    for k, (i, t, a) in enumerate(idx):
        Z, v = rows[i][1], rows[i][2]
        Xs[k] = np.r_[Z[t], Z[t] - Z[a], v[a], t - a]
    return Xs


def seq(rows, idx):
    S = np.empty((len(idx), W, rows[0][1].shape[1]), np.float32)
    st = np.empty((len(idx), rows[0][1].shape[1] + 2), np.float32)
    for k, (i, t, a) in enumerate(idx):
        Z, v = rows[i][1], rows[i][2]
        lo = t - W + 1
        S[k] = Z[lo:t + 1] if lo >= 0 else np.r_[np.repeat(Z[:1], -lo, 0), Z[:t + 1]]
        st[k] = np.r_[Z[a], v[a] / 30.0, (t - a) / 120.0]
    return S, st


def target(rows, idx):
    return np.array([rows[i][2][t] - rows[i][2][a] for i, t, a in idx], np.float32)


if not TABULAR_ONLY:
    # ---------------- sequence models ----------------
    class Head(nn.Module):
        def __init__(self, d_seq, d_static):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d_seq + d_static, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, h, s):
            return self.mlp(torch.cat([h, s], 1)).squeeze(1)


    class RNN(nn.Module):
        def __init__(self, kind, n_in, d_static, hid=64):
            super().__init__()
            self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(n_in, hid, num_layers=2, batch_first=True, dropout=0.1)
            self.head = Head(hid, d_static)

        def forward(self, x, s):
            o, _ = self.rnn(x)
            return self.head(o[:, -1], s)


    class CNN1D(nn.Module):
        def __init__(self, n_in, d_static, ch=64):
            super().__init__()
            self.net = nn.Sequential(nn.Conv1d(n_in, ch, 3, padding=1), nn.ReLU(), nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU())
            self.head = Head(2 * ch, d_static)

        def forward(self, x, s):
            h = self.net(x.transpose(1, 2))
            return self.head(torch.cat([h.mean(2), h[:, :, -1]], 1), s)


    class TCN(nn.Module):
        def __init__(self, n_in, d_static, ch=64):
            super().__init__()
            layers, c = [], n_in
            for dil in (1, 2, 4, 8):
                layers += [nn.ConstantPad1d((2 * dil, 0), 0.0), nn.Conv1d(c, ch, 3, dilation=dil), nn.ReLU()]
                c = ch
            self.net = nn.Sequential(*layers)
            self.head = Head(ch, d_static)

        def forward(self, x, s):
            return self.head(self.net(x.transpose(1, 2))[:, :, -1], s)


    class CNNLSTM(nn.Module):
        def __init__(self, n_in, d_static, ch=64, hid=64):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv1d(n_in, ch, 3, padding=1), nn.ReLU(), nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU())
            self.rnn = nn.LSTM(ch, hid, batch_first=True)
            self.head = Head(hid, d_static)

        def forward(self, x, s):
            o, _ = self.rnn(self.cnn(x.transpose(1, 2)).transpose(1, 2))
            return self.head(o[:, -1], s)


    class Transformer(nn.Module):
        def __init__(self, n_in, d_static, d=64):
            super().__init__()
            self.inp = nn.Linear(n_in, d)
            self.pos = nn.Parameter(torch.randn(1, W, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(enc, 2)
            self.head = Head(d, d_static)

        def forward(self, x, s):
            return self.head(self.enc(self.inp(x) + self.pos)[:, -1], s)


    def fit_seq(make, rows, idx_tr, idx_va, epochs=8, bs=1024, lr=1e-3):
        torch.manual_seed(0)
        S, st = seq(rows, idx_tr); y = target(rows, idx_tr)
        Sv, stv = seq(rows, idx_va); yv = target(rows, idx_va)
        net = make().to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
        best, best_state = 1e9, None
        S_t, st_t, y_t = torch.from_numpy(S), torch.from_numpy(st), torch.from_numpy(y)
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(y_t))
            for b in range(0, len(perm), bs):
                j = perm[b:b + bs]
                loss = nn.functional.mse_loss(net(S_t[j].to(DEV), st_t[j].to(DEV)), y_t[j].to(DEV))
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                pv = torch.cat([net(torch.from_numpy(Sv[b:b + 4096]).to(DEV), torch.from_numpy(stv[b:b + 4096]).to(DEV)).cpu() for b in range(0, len(yv), 4096)]).numpy()
            val = float(np.mean((pv - yv) ** 2))
            if val < best:
                best, best_state = val, {k: v.detach().clone() for k, v in net.state_dict().items()}
            print(f"    epoch {ep + 1} held-out mse {val:.3f}", flush=True)
        net.load_state_dict(best_state)
        net.eval()

        def predict(rows_, idx):
            S_, st_ = seq(rows_, idx)
            with torch.no_grad():
                return torch.cat([net(torch.from_numpy(S_[b:b + 4096]).to(DEV), torch.from_numpy(st_[b:b + 4096]).to(DEV)).cpu() for b in range(0, len(idx), 4096)]).numpy()
        n_params = sum(p.numel() for p in net.parameters())
        return predict, n_params * 4 / 1e6




def evaluate(predict, rows, windows, label, arm):
    idx, meta = [], []
    for i, a, L in windows:
        for t in range(a + 1, a + 1 + L):
            idx.append((i, t, a))
        meta.append((i, a, L))
    t0 = time.time()
    p = predict(rows, np.array(idx))
    ms = (time.time() - t0) / len(idx) * 1e3
    out, k = [], 0
    for i, a, L in meta:
        v = rows[i][2]
        tt = np.arange(a + 1, a + 1 + L)
        pred = np.clip(v[a] + p[k:k + L], 0, None); k += L
        out.append(dict(set=label, arm=arm, L=L, err=abs(pred.sum() - v[tt].sum()), dist=v[tt].sum(), speed=np.abs(pred - v[tt]).mean() * 3.6, hard=abs(v[tt[-1]] - v[a]) > 5))
    return pd.DataFrame(out), ms


if __name__ == "__main__":
    only = sys.argv[1:]
    R_tr, R_val, R_comma = data()
    T, mu, sd = standardise(R_tr)
    V, _, _ = standardise(R_val, mu, sd)
    Cm, _, _ = standardise(R_comma, mu, sd)
    rng = np.random.default_rng(0)
    idx = train_index(T, rng)
    recs = np.array([I.recording(T[i][0]) if "__" not in T[i][0] else "_".join(T[i][0].split("__")[:3]) for i in idx[:, 0]])
    held = set(np.random.default_rng(1).choice(np.unique(recs), max(1, len(np.unique(recs)) // 10), replace=False))
    is_va = np.array([r in held for r in recs])
    idx_tr, idx_va = idx[~is_va], idx[is_va]
    sub = np.random.default_rng(2).choice(len(idx_tr), min(240000, len(idx_tr)), replace=False)
    idx_tr = idx_tr[sub]
    Wv, Wc = test_windows(V, np.random.default_rng(3)), test_windows(Cm, np.random.default_rng(4))
    print("train pairs", len(idx_tr), "held-out pairs", len(idx_va), "| test windows IO", len(Wv), "comma", len(Wc), "| device", DEV, flush=True)
    n_f = T[0][1].shape[1]
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    if TABULAR_ONLY:
        import xgboost as xgb
    tabular = {} if not TABULAR_ONLY else {
        "Gradient-boosted trees (ours)": lambda: HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4),
        "XGBoost": lambda: xgb.XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=4),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=100, min_samples_leaf=20, max_features=0.33, max_samples=0.5, n_jobs=-1, random_state=4),
        "SVR (RBF, 15k samples)": lambda: SVR(C=10.0, epsilon=0.2, gamma="scale"),
        "Ridge (linear baseline)": lambda: Ridge(alpha=10.0),
    }
    sequence = {} if TABULAR_ONLY else {
        "LSTM": lambda: RNN("lstm", n_f, n_f + 2), "GRU": lambda: RNN("gru", n_f, n_f + 2), "1D CNN": lambda: CNN1D(n_f, n_f + 2),
        "TCN": lambda: TCN(n_f, n_f + 2), "CNN-LSTM": lambda: CNNLSTM(n_f, n_f + 2), "Transformer": lambda: Transformer(n_f, n_f + 2),
    }
    results, summary = [], []
    Xtr, ytr = tab(T, idx_tr), target(T, idx_tr)
    for name, make in {**tabular, **sequence}.items():
        if only and not any(o.lower() in name.lower() for o in only):
            continue
        t0 = time.time()
        print(name, flush=True)
        if name in tabular:
            n = 15000 if name.startswith("SVR") else len(ytr)
            pick = np.random.default_rng(5).choice(len(ytr), n, replace=False) if n < len(ytr) else slice(None)
            m = make().fit(Xtr[pick], ytr[pick])
            size = len(pickle.dumps(m)) / 1e6
            predict = lambda rows, idx, m=m: m.predict(tab(rows, idx))
        else:
            predict, size = fit_seq(make, T, idx_tr, idx_va)
        fit_s = time.time() - t0
        for rows, wins, label in ((V, Wv, "IO-VNBD validation"), (Cm, Wc, "comma (unseen car)")):
            r, ms = evaluate(predict, rows, wins, label, name)
            results.append(r)
            g = r.groupby("L")
            summary.append(dict(arm=name, set=label, d30=100 * g.get_group(30).err.sum() / g.get_group(30).dist.sum(), d60=100 * g.get_group(60).err.sum() / g.get_group(60).dist.sum(),
                                d120=100 * g.get_group(120).err.sum() / g.get_group(120).dist.sum(), speed_kmh=r.speed.mean(), fit_min=fit_s / 60, size_mb=size, ms_per_second=ms))
        print(pd.DataFrame(summary[-2:]).round(2).to_string(index=False), flush=True)
        tag = "tab" if TABULAR_ONLY else "seq"
        pd.concat(results).to_csv(f"{OUT}/exp69_windows_{tag}.csv", index=False)
        pd.DataFrame(summary).to_csv(f"{OUT}/exp69_summary_{tag}.csv", index=False)
    S = pd.DataFrame(summary)
    pd.set_option("display.width", 220)
    print("\n" + S.round(2).sort_values(["set", "d60"]).to_string(index=False))
