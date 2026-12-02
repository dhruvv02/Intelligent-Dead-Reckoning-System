"""exp71: the deep sequence models of exp69 trained properly, and with fixes aimed at unseen vehicles.
exp69 used a constant learning rate of 1e-3, 8 epochs, no warm-up or clipping, and its held-out curves jumped about. Here:
  tuned:    AdamW, lr 3e-4 with 1 epoch of linear warm-up then cosine decay, gradient clipping at 1, dropout 0.2, weight decay 1e-2, up to 25 epochs,
            best held-out epoch kept (held-out = 10% of training recordings).
  +W60:     window of 60 s instead of 20 s.
  +instnorm: each drive's features standardised by that drive's own running mean and spread (past only), to remove vehicle-specific levels.
  +aug:     per-sample random rescaling of the vibration feature groups during training (as exp52).
Same data, windows and scoring as exp69 (IO-VNBD validation, comma chunks 3-4 unseen). usage: python3 lab/exp71_tuned_deep.py [arm ...]"""
import math
import os
import sys
import time

import common
import numpy as np
import pandas as pd
import torch
from torch import nn

import exp69_speed_zoo as Z

OUT = common.HERE + "/out"


def running_norm(rows, warm=60):
    """Each drive's features minus their running mean, over their running spread (past only)."""
    out = []
    for name, F, v in rows:
        S = pd.DataFrame(F.astype(np.float64))
        mu = S.expanding(min_periods=1).mean().values.copy()
        sd = S.expanding(min_periods=2).std().bfill().values.copy() + 0.1
        mu[:warm] = mu[warm] if len(F) > warm else mu[-1]
        sd[:warm] = sd[warm] if len(F) > warm else sd[-1]
        out.append((name, ((F - mu) / sd).astype(np.float32), v))
    return out


def vib_cols(columns):
    return [i for i, c in enumerate(columns) if c.startswith(("vert_", "horiz_"))]


class Tuned:
    def __init__(self, kind, n_f, window, dropout=0.2):
        Z.W = window
        if kind == "transformer":
            class T(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.inp = nn.Linear(n_f, 64)
                    s.pos = nn.Parameter(torch.randn(1, window, 64) * 0.02)
                    s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, dropout=dropout, batch_first=True, norm_first=True), 2)
                    s.head = Z.Head(64, n_f + 2)

                def forward(s, x, st):
                    return s.head(s.enc(s.inp(x) + s.pos)[:, -1], st)
            self.net = T()
        else:
            class L(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.rnn = nn.LSTM(n_f, 64, num_layers=2, batch_first=True, dropout=dropout)
                    s.head = Z.Head(64, n_f + 2)

                def forward(s, x, st):
                    o, _ = s.rnn(x)
                    return s.head(o[:, -1], st)
            self.net = L()


def fit(kind, rows, idx_tr, idx_va, window, aug_cols=None, epochs=25, bs=512, lr=3e-4):
    torch.manual_seed(0)
    Z.W = window
    S, st = Z.seq(rows, idx_tr); y = Z.target(rows, idx_tr)
    Sv, stv = Z.seq(rows, idx_va); yv = Z.target(rows, idx_va)
    net = Tuned(kind, S.shape[2], window).net.to(Z.DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2)
    steps = epochs * math.ceil(len(y) / bs)
    warm = math.ceil(len(y) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(steps - warm, 1))))
    S_t, st_t, y_t = torch.from_numpy(S), torch.from_numpy(st), torch.from_numpy(y)
    rng = torch.Generator().manual_seed(1)
    best, best_state, curve = 1e9, None, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(y_t), generator=rng)
        for b in range(0, len(perm), bs):
            j = perm[b:b + bs]
            xb, sb = S_t[j].clone(), st_t[j].clone()
            if aug_cols:                                                   # rescale vibration groups, as another car or mount would
                g = torch.exp(torch.empty(len(j), 1, 1).uniform_(math.log(0.6), math.log(1.6), generator=rng))
                xb[:, :, aug_cols] = xb[:, :, aug_cols] * g
                sb[:, aug_cols] = sb[:, aug_cols] * g[:, :, 0]
            loss = nn.functional.mse_loss(net(xb.to(Z.DEV), sb.to(Z.DEV)), y_t[j].to(Z.DEV))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(torch.from_numpy(Sv[b:b + 4096]).to(Z.DEV), torch.from_numpy(stv[b:b + 4096]).to(Z.DEV)).cpu() for b in range(0, len(yv), 4096)]).numpy()
        val = float(np.mean((pv - yv) ** 2)); curve.append(round(val, 2))
        if val < best:
            best, best_state = val, {k: v.detach().clone() for k, v in net.state_dict().items()}
    print("    held-out curve:", curve, flush=True)
    net.load_state_dict(best_state); net.eval()

    def predict(rows_, idx):
        Z.W = window
        S_, st_ = Z.seq(rows_, idx)
        with torch.no_grad():
            return torch.cat([net(torch.from_numpy(S_[b:b + 4096]).to(Z.DEV), torch.from_numpy(st_[b:b + 4096]).to(Z.DEV)).cpu() for b in range(0, len(idx), 4096)]).numpy()
    return predict


if __name__ == "__main__":
    only = sys.argv[1:]
    R_tr, R_val, R_comma = Z.data()
    columns = list(R_tr[0][1].columns)
    T, mu, sd = Z.standardise(R_tr); V, _, _ = Z.standardise(R_val, mu, sd); Cm, _, _ = Z.standardise(R_comma, mu, sd)
    TN, VN, CN = running_norm(T), running_norm(V), running_norm(Cm)
    idx = Z.train_index(T, np.random.default_rng(0))
    recs = np.array(["_".join(T[i][0].split("__")[:3]) if "__" in T[i][0] else Z.I.recording(T[i][0]) for i in idx[:, 0]])
    held = set(np.random.default_rng(1).choice(np.unique(recs), max(1, len(np.unique(recs)) // 10), replace=False))
    is_va = np.array([r in held for r in recs])
    idx_tr, idx_va = idx[~is_va], idx[is_va]
    idx_tr = idx_tr[np.random.default_rng(2).choice(len(idx_tr), min(240000, len(idx_tr)), replace=False)]
    Wv, Wc = Z.test_windows(V, np.random.default_rng(3)), Z.test_windows(Cm, np.random.default_rng(4))
    vc = vib_cols(columns)
    arms = []
    for kind in ("transformer", "lstm"):
        arms += [(f"{kind} tuned", kind, 20, False, False), (f"{kind} tuned +W60", kind, 60, False, False),
                 (f"{kind} tuned +instnorm", kind, 20, True, False), (f"{kind} tuned +aug", kind, 20, False, True),
                 (f"{kind} tuned +W60 +instnorm +aug", kind, 60, True, True)]
    summary = []
    for name, kind, window, inst, aug in arms:
        if only and not any(o.lower() in name.lower() for o in only):
            continue
        print(name, flush=True); t0 = time.time()
        tr, va, cm = (TN, VN, CN) if inst else (T, V, Cm)
        Z.W = window
        Wv2 = [w for w in Wv if w[1] >= window]; Wc2 = [w for w in Wc if w[1] >= window]
        predict = fit(kind, tr, idx_tr, idx_va, window, vc if aug else None)
        for rows, wins, label in ((va, Wv2, "IO-VNBD validation"), (cm, Wc2, "comma (unseen car)")):
            r, _ = Z.evaluate(predict, rows, wins, label, name)
            g = r.groupby("L")
            summary.append(dict(arm=name, set=label, d30=100 * g.get_group(30).err.sum() / g.get_group(30).dist.sum(), d60=100 * g.get_group(60).err.sum() / g.get_group(60).dist.sum(),
                                d120=100 * g.get_group(120).err.sum() / g.get_group(120).dist.sum(), speed_kmh=r.speed.mean(), fit_min=(time.time() - t0) / 60))
        print(pd.DataFrame(summary[-2:]).round(2).to_string(index=False), flush=True)
        pd.DataFrame(summary).to_csv(f"{OUT}/exp71_summary.csv", index=False)
