"""Member 1: InceptionTime (Ismail Fawaz et al. 2020), own PyTorch implementation, 5-seed average.

Usage: python src/inception.py cv|final|predict
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, N_CLASSES, load_clean, save_oof, save_test, seed_everything, splits  # noqa: E402

DEVICE = torch.device("cuda")
MAXLEN = 352


def to_tensor(X):
    """Zero-pad every segment to MAXLEN; returns (N, 5, MAXLEN) and the valid lengths."""
    out = np.zeros((len(X), 5, MAXLEN), np.float32)
    lengths = np.zeros(len(X), np.int64)
    for i, x in enumerate(X):
        T = min(len(x), MAXLEN)
        out[i, :, :T] = x[:T].T
        lengths[i] = T
    return torch.tensor(out), torch.tensor(lengths)


def valid_mask(X, L):
    return (torch.arange(X.shape[2], device=X.device)[None] < L[:, None]).float()[:, None]


def rms_normalize(X, L):
    """Divide each segment by its own per-channel RMS over the valid length."""
    mask = valid_mask(X, L)
    rms = ((X**2 * mask).sum(2, keepdim=True) / L[:, None, None]).sqrt().clamp_min(1e-6)
    return X / rms * mask


def augment(X, L, stretch):
    """Time stretch, per-channel gain, additive noise and channel dropout, per training batch."""
    B = X.shape[0]
    X = X.clone()
    L = L.clone()
    if stretch > 0:
        out = torch.zeros_like(X)
        f = torch.empty(B).uniform_(1 - stretch, 1 + stretch)
        for i in range(B):
            T = int(L[i])
            nT = int(min(MAXLEN, max(16, round(T * f[i].item()))))
            out[i, :, :nT] = F.interpolate(
                X[i : i + 1, :, :T], size=nT, mode="linear", align_corners=True
            )[0]
            L[i] = nT
        X = out
    mask = valid_mask(X, L)
    X = X * torch.empty(B, 5, 1, device=X.device).uniform_(0.7, 1.4)
    X = X + 0.05 * torch.randn_like(X) * X.std(2, keepdim=True)
    drop = (torch.rand(B, 5, 1, device=X.device) < 0.05).float()
    X = X * (1 - drop)
    return X * mask, L


class InceptionModule(nn.Module):
    # Kernel sizes 9/19/39 instead of the paper's 10/20/40, so that "same" padding is symmetric.
    def __init__(self, i, nf=32, ks=(9, 19, 39)):
        super().__init__()
        self.bott = nn.Conv1d(i, nf, 1, bias=False) if i > 1 else nn.Identity()
        bi = nf if i > 1 else i
        self.convs = nn.ModuleList([nn.Conv1d(bi, nf, k, padding=k // 2, bias=False) for k in ks])
        self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(i, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(ks) + 1))

    def forward(self, x):
        b = self.bott(x)
        return F.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], 1)))


class InceptionNet(nn.Module):
    """Residual shortcut every 3 modules; masked mean + masked max pooling + log length; linear head."""

    def __init__(self, nf=32, depth=6, drop=0.3):
        super().__init__()
        C = nf * 4
        self.mods = nn.ModuleList([InceptionModule(5 if d == 0 else C, nf) for d in range(depth)])
        self.short = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(5 if d == 0 else C, C, 1, bias=False), nn.BatchNorm1d(C))
                for d in range(0, depth, 3)
            ]
        )
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * C + 1, N_CLASSES))

    def forward(self, x, L):
        mask = (torch.arange(x.shape[2], device=x.device)[None] < L[:, None])[:, None]
        res = x
        h = x
        for d, m in enumerate(self.mods):
            h = m(h) * mask
            if d % 3 == 2:
                h = F.relu(h + self.short[d // 3](res)) * mask
                res = h
        mean = h.sum(2) / L[:, None].float()
        mx = h.masked_fill(~mask, -1e9).max(2).values
        return self.head(torch.cat([mean, mx, torch.log(L.float())[:, None] / 5.0], 1))


def new_net(cfg):
    return InceptionNet(cfg.width // 2, cfg.depth, cfg.drop).to(DEVICE)


def predict(net, X, L):
    net.eval()
    with torch.no_grad():
        return net(rms_normalize(X, L), L).softmax(1).cpu().numpy()


def train_predict(cfg, Xtr, Ltr, ytr, Xte, Lte, seed, save=None):
    seed_everything(seed)
    Xtr, Ltr, ytr = Xtr.to(DEVICE), Ltr.to(DEVICE), torch.tensor(ytr).to(DEVICE)
    net = new_net(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps = cfg.epochs * int(np.ceil(len(ytr) / cfg.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.2
    )
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(cfg.epochs):
        net.train()
        perm = torch.randperm(len(ytr), generator=g).to(DEVICE)
        for b in range(0, len(ytr), cfg.bs):
            idx = perm[b : b + cfg.bs]
            xb, lb = augment(Xtr[idx], Ltr[idx], cfg.stretch)
            loss = F.cross_entropy(net(rms_normalize(xb, lb), lb), ytr[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    if save:
        torch.save(net.state_dict(), save)
    return predict(net, Xte.to(DEVICE), Lte.to(DEVICE))


def weights_path(s):
    return f"{MODELS}/inception_seed{1000 + s}.pt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cv", "final", "predict"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--width", type=int, default=64, help="filters per branch = width // 2")
    p.add_argument("--drop", type=float, default=0.3)
    p.add_argument("--stretch", type=float, default=0.15)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--tag", default="d_incep_sample_e200_x5")
    cfg = p.parse_args()
    D = load_clean("notch")
    X, L = to_tensor(D["X"])
    y = D["y"]
    if cfg.mode == "cv":
        prob = np.zeros((len(y), N_CLASSES))
        for s in range(cfg.seeds):
            for k, (tr, va) in enumerate(splits(D, "cv")):
                prob[va] += train_predict(cfg, X[tr], L[tr], y[tr], X[va], L[va], seed=100 * s + k)
        dev = D["split"] == "dev"
        save_oof(cfg.tag, y[dev], prob[dev] / cfg.seeds, cfg)
    elif cfg.mode == "final":
        [(tr, te)] = splits(D, "final")
        prob = np.mean(
            [
                train_predict(
                    cfg, X[tr], L[tr], y[tr], X[te], L[te], seed=1000 + s, save=weights_path(s)
                )
                for s in range(cfg.seeds)
            ],
            0,
        )
        save_test(cfg.tag, prob)
    else:
        te = np.where(D["split"] == "test")[0]
        probs = []
        for s in range(cfg.seeds):
            net = new_net(cfg)
            net.load_state_dict(torch.load(weights_path(s), map_location=DEVICE))
            probs.append(predict(net, X[te].to(DEVICE), L[te].to(DEVICE)))
        save_test(cfg.tag, np.mean(probs, 0))


if __name__ == "__main__":
    main()
