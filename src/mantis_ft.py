"""Member 2: full fine-tuning of the pretrained Mantis-8M, with augmentation, 3-seed average (.venv-tsfm).

Usage: python src/mantis_ft.py --mode cv|final|predict
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, N_CLASSES, load_clean, save_oof, save_test, seed_everything, splits  # noqa: E402
import mantis.trainer.trainer as mtr  # noqa: E402
from mantis.architecture import Mantis8M  # noqa: E402
from mantis.trainer import MantisTrainer  # noqa: E402

REPO, REVISION = "paris-noah/Mantis-8M", "bc7d5ab40c02133386a28e2c127f35c17c86901d"
LENGTH = 512


def augment(x, rng):
    """Smooth non-linear time warp with a random edge crop, per-channel gain, additive noise. x: (C, LENGTH)."""
    C, T = x.shape
    knots = np.cumsum(np.clip(1 + rng.normal(0, 0.15, 5), 0.5, 1.5))
    knots = np.r_[0, knots] / knots[-1]
    a, b = rng.uniform(0, 0.08), rng.uniform(0.92, 1.0)
    src = (np.interp(np.linspace(0, 1, T), np.linspace(0, 1, 6), knots) * (b - a) + a) * (T - 1)
    z = np.stack([np.interp(src, np.arange(T), x[c]) for c in range(C)])
    z = z * rng.uniform(0.8, 1.25, (C, 1))
    return (z + rng.normal(0, 0.05, z.shape) * z.std(1, keepdims=True)).astype(np.float32)


class AugDataset(torch.utils.data.Dataset):
    """Replaces mantis' LabeledDataset, which MantisTrainer.fit uses for the training data only."""

    rng = np.random.default_rng(0)
    p_aug = 0.0

    def __init__(self, x, y):
        self.x = np.asarray(x, np.float32)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i]
        if self.rng.random() < self.p_aug:
            x = augment(x, self.rng)
        return torch.from_numpy(np.ascontiguousarray(x)), self.y[i]


def resample(X):
    out = np.zeros((len(X), 5, LENGTH), np.float32)
    for i, x in enumerate(X):
        t = np.linspace(0, len(x) - 1, LENGTH)
        out[i] = np.stack([np.interp(t, np.arange(len(x)), x[:, c]) for c in range(5)])
    return out


def pretrained():
    net = Mantis8M(device="cuda").from_pretrained(REPO, revision=REVISION)
    return net, MantisTrainer(device="cuda", network=net)


def fit_predict(cfg, X, y, tr, va, seed):
    seed_everything(seed)
    AugDataset.rng = np.random.default_rng(seed)
    net, trainer = pretrained()
    trainer.fit(
        X[tr],
        y[tr],
        fine_tuning_type="full",
        num_epochs=cfg.epochs,
        batch_size=cfg.bs,
        base_learning_rate=cfg.lr,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
    )
    return trainer, trainer.predict_proba(X[va])


def load_finetuned(path):
    """The network fit() builds (encoder + BatchNorm1d + Linear head), with saved weights."""
    net, trainer = pretrained()
    width = net.hidden_dim * 5
    head = nn.Sequential(nn.BatchNorm1d(width), nn.Linear(width, N_CLASSES))
    trainer.fine_tuned_model = mtr.FineTuningNetwork(net, head, None).to("cuda")
    trainer.fine_tuning_type = "full"
    trainer.fine_tuned_model.load_state_dict(torch.load(path, map_location="cuda"))
    return trainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="cv", choices=["cv", "final", "predict"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--aug", type=float, default=0.5)
    p.add_argument("--seeds", default="0,1,2")
    cfg = p.parse_args()
    seeds = [int(s) for s in cfg.seeds.split(",")]
    base = f"mantisft_e{cfg.epochs}_lr{cfg.lr}" + (f"_aug{cfg.aug}" if cfg.aug else "")
    ensemble_tag = base + "_seeds" + "-".join(map(str, seeds))
    if cfg.aug:
        AugDataset.p_aug = cfg.aug
        mtr.LabeledDataset = AugDataset

    D = load_clean("notch")
    X, y = resample(D["X"]), D["y"]
    dev, test = D["split"] == "dev", D["split"] == "test"
    if cfg.mode == "predict":
        probs = [
            load_finetuned(f"{MODELS}/mantis_seed{s}.pt").predict_proba(X[test]) for s in seeds
        ]
        # float64 like the training path, where the seed probabilities sit in a float64 array
        save_test(ensemble_tag if len(seeds) > 1 else base, np.mean(np.array(probs, np.float64), 0))
        return

    probs = {}
    for s in seeds:
        prob = np.zeros((len(y), N_CLASSES))
        for k, (tr, va) in enumerate(splits(D, cfg.mode)):
            trainer, prob[va] = fit_predict(cfg, X, y, tr, va, seed=k if s == 0 else 1000 * s + k)
            if cfg.mode == "final":
                torch.save(trainer.fine_tuned_model.state_dict(), f"{MODELS}/mantis_seed{s}.pt")
            print(f"seed {s} fold {k} done", flush=True)
            del trainer
            torch.cuda.empty_cache()
        probs[s] = prob
        tag = base + ("" if s == 0 else f"_s{s}")
        if cfg.mode == "final":
            save_test(tag, prob[test])
        else:
            save_oof(tag, y[dev], prob[dev], cfg)
    if len(seeds) > 1:
        prob = np.mean([probs[s] for s in seeds], 0)
        if cfg.mode == "final":
            save_test(ensemble_tag, prob[test])
        else:
            save_oof(ensemble_tag, y[dev], prob[dev], cfg)


if __name__ == "__main__":
    main()
