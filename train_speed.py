"""Trains one speed model. usage: python3 train_speed.py --seed 0 [--no-road] [--name gru]"""
import argparse
import time

import numpy as np
import torch

import config
import data as dataset
from speed_net import Scaler, SpeedNet, loss_fn, make_inputs


def sample_batch(names, drives, scaler, level, rng, batch, gain_sd, use_road):
    X, Y, V0 = [], [], []
    weights = np.array([len(drives[n]["v"]) for n in names], float)
    for name in rng.choice(names, batch, p=weights / weights.sum()):
        d = drives[name]
        moving = dataset.start_candidates(d)
        s = int(rng.choice(moving))
        F = d["F"]
        if gain_sd:                                           # a different phone or mount: stronger or weaker vibration
            F = F[s:s + config.OUTAGE_S + 1].copy()
            F[:, level] *= rng.lognormal(0, gain_sd)
            start, full = 0, F
        else:
            start, full = s, F
        road = d["road"][s:s + config.OUTAGE_S + 1] if gain_sd else d["road"]
        road = road if use_road else np.full_like(road, np.nan)
        v0 = float(d["v"][s] + rng.normal(0, 0.3))            # GPS speed is not perfect
        X.append(make_inputs(full, road, start, config.OUTAGE_S, v0, scaler))
        Y.append(d["v"][s + 1:s + config.OUTAGE_S + 1] - v0)
        V0.append(v0)
    return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)), torch.tensor(V0)


def distance_error(net, names, drives, scaler, device, use_road, per_drive=15):
    """Mean error in distance after a full outage, in % of distance, on recordings not used for training."""
    net.eval()
    rng = np.random.default_rng(123)
    err, dist = 0.0, 0.0
    with torch.no_grad():
        for name in names:
            d = drives[name]
            moving = dataset.start_candidates(d)
            if not len(moving):
                continue
            for s in rng.choice(moving, min(per_drive, len(moving)), replace=False):
                road = d["road"] if use_road else np.full_like(d["road"], np.nan)
                x = torch.from_numpy(make_inputs(d["F"], road, int(s), config.OUTAGE_S, float(d["v"][s]), scaler))[None].to(device)
                dv = net(x)[0][0].cpu().numpy()
                true = d["v"][s + 1:s + config.OUTAGE_S + 1]
                err += abs(np.clip(d["v"][s] + dv, 0, None).sum() - true.sum())
                dist += true.sum()
    net.train()
    return 100 * err / max(dist, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="gru")
    ap.add_argument("--no-road", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gain", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--leave-out", type=int, default=None, help="leave out this stacking fold of recordings")
    a = ap.parse_args()
    use_road = not a.no_road
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    drives, columns = dataset.load_dataset()
    train, inner, _ = dataset.split_names(drives)
    if a.leave_out is not None:
        left_out = dataset.stack_folds(drives)[a.leave_out]
        train, inner = [n for n in train if n not in left_out], [n for n in inner if n not in left_out]
    scaler = Scaler().fit(np.vstack([drives[n]["F"] for n in train]), np.vstack([drives[n]["road"] for n in train]))
    level = dataset.level_columns(columns)
    n_inputs = make_inputs(drives[train[0]]["F"], drives[train[0]]["road"], 0, 2, 10.0, scaler).shape[1]
    net = SpeedNet(n_inputs, a.hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tag = f"{a.name}{'_noroad' if a.no_road else ''}_{a.seed}"
    best, wait, t0 = 1e9, 0, time.time()
    print(f"{tag}: {len(train)} train and {len(inner)} early-stopping drives, {n_inputs} inputs, {sum(p.numel() for p in net.parameters()):,} parameters on {device}", flush=True)
    for epoch in range(a.epochs):
        total = 0.0
        for _ in range(a.steps):
            x, y, v0 = sample_batch(train, drives, scaler, level, rng, a.batch, a.gain, use_road)
            x, y, v0 = x.to(device), y.to(device), v0.to(device)
            dv, log_var, _ = net(x)
            loss = loss_fn(dv, log_var, y, v0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        score = distance_error(net, inner, drives, scaler, device, use_road)
        print(f"{tag} epoch {epoch + 1:2d} loss {total / a.steps:6.3f} early-stopping distance error {score:5.2f}%  ({time.time() - t0:.0f} s)", flush=True)
        if score < best:
            best, wait = score, 0
            torch.save({"state": net.state_dict(), "n_inputs": n_inputs, "hidden": a.hidden, "scaler": scaler, "use_road": use_road, "score": score}, config.OUT / f"{tag}.pt")
        else:
            wait += 1
            if wait >= a.patience:
                break
    print(f"{tag} best {best:.2f}%", flush=True)


if __name__ == "__main__":
    main()
