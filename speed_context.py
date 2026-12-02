"""Speed model that also sees the minutes before the outage, as a navigation system really can.

Before the cut the GRU sees the sensors and the GPS speed, so it can learn how this car and phone behave.
After the cut the speed input is hidden and it must carry on from the sensors alone.

usage: python3 speed_context.py train --seed 0 [--extra]     --extra adds the six-phone drives to training
       python3 speed_context.py compare ctx_0 ctx_1 ctx_2
"""
import argparse
import glob
import os
import pickle
import time

import numpy as np
import torch
from torch import nn

import config
import data as dataset
import idr_all_in_one_new as legacy  # noqa: F401  needed to load the saved tree models

BEFORE, AFTER = 180, config.OUTAGE_S       # seconds of history, seconds of outage
EXTRA_PHONES = ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11")


class ContextNet(nn.Module):
    def __init__(self, n_inputs, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.enter = nn.Sequential(nn.Linear(n_inputs, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x):
        o = self.out(self.gru(self.enter(x))[0])
        return o[..., 0], o[..., 1].clamp(-4, 5)


def load_extra():
    out = {}
    for path in sorted(glob.glob(str(config.OUT / "hirate" / "*.npz"))):
        if os.path.basename(path)[:-4].split("__")[3] in EXTRA_PHONES:
            with np.load(path, allow_pickle=False) as z:
                out[os.path.basename(path)[:-4]] = {"F": z["F"], "v": z["v"], "recording": "__".join(os.path.basename(path).split("__")[:3])}
    return out


def starts(d):
    """Cut moments with history before and a full outage after, all with known speed and a moving car."""
    v = d["v"]
    n = len(v) - AFTER - 1
    if n <= BEFORE:
        return np.array([], int)
    known = np.isfinite(v).astype(np.int32)
    total = np.r_[0, np.cumsum(known)]
    full = total[np.arange(BEFORE, n) + AFTER + 1] - total[np.arange(BEFORE, n) - BEFORE] == BEFORE + AFTER + 1
    s = np.arange(BEFORE, n)[full]
    return s[v[s] > config.MIN_START_SPEED]


def make_inputs(F, v, s, scaler, v0_noise=0.0, gain=1.0, level=None):
    rows = np.arange(s - BEFORE, s + AFTER + 1)
    f = F[rows].copy()
    if gain != 1.0:
        f[:, level] *= gain
    f = np.clip(np.nan_to_num((f - scaler["mid"]) / scaler["iqr"]), -8, 8)
    seen = (rows <= s).astype(np.float32)
    speed = np.where(rows <= s, v[rows] + v0_noise, 0.0) / 30.0
    v0 = (v[s] + v0_noise) / 30.0
    elapsed = np.maximum(rows - s, 0) / AFTER
    return np.c_[f, seen, speed, np.full(len(rows), v0), elapsed].astype(np.float32)


def predict(nets, F, v, s, device="cpu"):
    out = []
    with torch.no_grad():
        for net, scaler in nets:
            x = torch.from_numpy(make_inputs(F, v, s, scaler))[None].to(device)
            out.append(net(x)[0][0, BEFORE + 1:].cpu().numpy())
    return np.clip(v[s] + np.mean(out, 0), 0, None)


def train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    drives, columns = dataset.load_dataset()
    tr, inner, _ = dataset.split_names(drives)
    pool = {n: drives[n] for n in tr}
    if a.extra:
        pool.update(load_extra())
    pool = {n: d for n, d in pool.items() if len(starts(d))}
    choices = {n: starts(d) for n, d in pool.items()}
    table = np.vstack([d["F"] for d in pool.values()])
    scaler = {"mid": np.nanmedian(table, 0), "iqr": np.nanpercentile(table, 75, 0) - np.nanpercentile(table, 25, 0) + 1e-3}
    level = dataset.level_columns(columns)
    names, weights = list(pool), np.array([len(choices[n]) for n in pool], float)
    n_inputs = len(columns) + 4
    net = ContextNet(n_inputs, a.hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tag = f"{a.name}_{a.seed}"
    best, wait, t0 = 1e9, 0, time.time()
    held = [n for n in inner if len(starts(drives[n]))]
    print(f"{tag}: {len(pool)} training drives, {len(held)} early-stopping drives, {sum(p.numel() for p in net.parameters()):,} parameters", flush=True)
    for epoch in range(a.epochs):
        total = 0.0
        for _ in range(a.steps):
            X, Y, V0 = [], [], []
            for n in rng.choice(names, a.batch, p=weights / weights.sum()):
                d, s = pool[n], int(rng.choice(choices[n]))
                noise = rng.normal(0, 0.3)
                X.append(make_inputs(d["F"], d["v"], s, scaler, noise, rng.lognormal(0, a.gain), level))
                V0.append(d["v"][s] + noise)
                Y.append(d["v"][s + 1:s + AFTER + 1] - V0[-1])
            x, y, v0 = torch.from_numpy(np.stack(X)).to(device), torch.from_numpy(np.stack(Y)).to(device), torch.tensor(V0, dtype=torch.float32).to(device)
            dv, log_var = net(x)
            dv, log_var = dv[:, BEFORE + 1:], log_var[:, BEFORE + 1:]
            nll = 0.5 * (log_var + (dv - y) ** 2 / log_var.exp()).mean()
            secs = torch.arange(1, AFTER + 1, device=device)[None]
            run = torch.cumsum((v0[:, None] + dv).clamp(min=0) - (v0[:, None] + y), 1) / secs
            loss = nll + nn.functional.smooth_l1_loss(run, torch.zeros_like(run))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        net.eval()
        err, dist, check = 0.0, 0.0, np.random.default_rng(123)
        for n in held:
            d = drives[n]
            for s in check.choice(starts(d), min(15, len(starts(d))), replace=False):
                g, t = predict([(net, scaler)], d["F"], d["v"], int(s), device), d["v"][s + 1:s + AFTER + 1]
                err, dist = err + abs(g.sum() - t.sum()), dist + t.sum()
        net.train()
        score = 100 * err / max(dist, 1.0)
        print(f"{tag} epoch {epoch + 1:2d} loss {total / a.steps:6.3f} early-stopping distance error {score:5.2f}% ({time.time() - t0:.0f} s)", flush=True)
        if score < best:
            best, wait = score, 0
            torch.save({"state": net.state_dict(), "n_inputs": n_inputs, "hidden": a.hidden, "scaler": scaler, "score": score}, config.OUT / f"{tag}.pt")
        else:
            wait += 1
            if wait >= a.patience:
                break
    print(f"{tag} best {best:.2f}%", flush=True)


def load_nets(tags):
    nets = []
    for tag in tags:
        c = torch.load(config.OUT / f"{tag}.pt", weights_only=False)
        net = ContextNet(c["n_inputs"], c["hidden"])
        net.load_state_dict(c["state"])
        nets.append((net.eval(), c["scaler"]))
    return nets


def compare(groups):
    import pandas as pd
    drives, columns = dataset.load_dataset()
    with open(config.HGB_BASELINE_FILE, "rb") as f:
        trees = pickle.load(f)
    order = [columns.index(c) for c in trees.columns]
    sets = {g: load_nets(g.split(",")) for g in groups}
    rng, rows = np.random.default_rng(7), []
    for name in dataset.split_names(drives)[2]:
        d = drives[name]
        if len(starts(d)) < 30:
            continue
        F = d["F"][:, order]
        for s in rng.choice(starts(d), 30, replace=False):
            s, v0 = int(s), float(d["v"][s])
            true = d["v"][s + 1:s + AFTER + 1]
            guess = {"hold speed": np.full(AFTER, v0), "trees": trees.predict_anchored(F, s, v0, AFTER)[0],
                     "trees + road": np.array([trees.predict_road_speed(F, s, t, v0, d["road"][t], d["road"][s]) for t in range(s + 1, s + AFTER + 1)])}
            for g, nets in sets.items():
                guess[g.split(",")[0].rsplit("_", 1)[0]] = predict(nets, d["F"], d["v"], s)
            for method, g in guess.items():
                for L in (30, 60, 120):
                    rows.append(dict(method=method, L=L, dist=true[:L].sum(), err=abs(g[:L].sum() - true[:L].sum())))
    r = pd.DataFrame(rows)
    r = r[r.dist > 20]
    r["pct"] = 100 * r.err / r.dist
    print(r.groupby(["method", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean())), include_groups=False).round(2).unstack("L").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "compare"])
    ap.add_argument("groups", nargs="*", help="compare: comma-joined model names, one group per ensemble")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="ctx")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gain", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    train(args) if args.what == "train" else compare(args.groups)
