"""Small CPU-trainable CNN for wafer-map pattern classification (torch is imported lazily so the rest of
the package, and CI, do not need it).

Input: 2-channel maps from wafermap.resample (die coverage, failing-die coverage), uint8-scaled.
Class imbalance: class-weighted cross-entropy with w_c proportional to (n_max / n_c)^0.5, plus
optional dihedral (rotation / flip) augmentation, which is label-preserving for these pattern classes.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from waferdmaic.metrics import report
from waferdmaic.wafermap import CLASSES


def build_model(n_classes: int = len(CLASSES), width: int = 32):
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(2, width), block(width, 2 * width), block(2 * width, 4 * width),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(4 * width, n_classes),
    )


def dihedral(x, k: int):
    """Apply one of the 8 dihedral transforms (k = 0..7) to a (N, C, H, W) tensor."""
    import torch

    if k >= 4:
        x = torch.flip(x, dims=[3])
    return torch.rot90(x, k % 4, dims=[2, 3])


def class_weights(y: np.ndarray, power: float = 0.5) -> np.ndarray:
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = (counts.max() / np.maximum(counts, 1)) ** power
    return w / w.mean()


def train(maps: np.ndarray, y: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, out_dir: Path, *, seed: int = 0,
          epochs: int = 10, batch: int = 256, lr: float = 2e-3, augment: bool = True, weighted: bool = True,
          width: int = 32, threads: int = 12, log=print) -> dict:
    """Train with per-epoch checkpoints in ``out_dir`` (resumes if a checkpoint exists).
    Keeps the epoch with the best validation macro-F1 (argmax decision)."""
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(threads)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = build_model(width=width)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(tr_idx) / batch)))
    w = torch.tensor(class_weights(y[tr_idx]) if weighted else np.ones(len(CLASSES)), dtype=torch.float32)
    state = {"epoch": 0, "best_f1": -1.0, "history": []}
    ck = out_dir / "last.pt"
    if ck.exists():
        c = torch.load(ck, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        state = c["state"]
        log(f"resumed at epoch {state['epoch']}")
    X = torch.from_numpy(maps)
    Y = torch.from_numpy(y.astype(np.int64))
    for ep in range(state["epoch"], epochs):
        t0 = time.time()
        model.train()
        rng = np.random.default_rng([seed, ep])  # per-epoch stream: identical whether or not the run was resumed
        perm = rng.permutation(tr_idx)
        tot = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i : i + batch]
            xb = X[b].float() / 255.0
            if augment:
                xb = dihedral(xb, int(rng.integers(8)))
            loss = F.cross_entropy(model(xb), Y[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        proba = predict_proba(model, maps[va_idx])
        f1 = report(y[va_idx], proba.argmax(1))["macro_f1"]
        state["history"].append({"epoch": ep + 1, "train_loss": tot / len(perm), "val_macro_f1": f1, "sec": time.time() - t0})
        log(f"epoch {ep+1}/{epochs} loss {tot/len(perm):.4f} val macro-F1 {f1:.4f} ({time.time()-t0:.0f}s)")
        if f1 > state["best_f1"]:
            state["best_f1"] = f1
            state["best_epoch"] = ep + 1
            torch.save(model.state_dict(), out_dir / "best.pt")
        state["epoch"] = ep + 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": state}, ck)
    (out_dir / "train_state.json").write_text(json.dumps(state, indent=2))
    return state


def load(path: Path, width: int = 32):
    import torch

    m = build_model(width=width)
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    return m


def predict_proba(model, maps: np.ndarray, tta: int | None = None, batch: int = 2048) -> np.ndarray:
    """Softmax probabilities; ``tta`` = dihedral transform index applied before inference (None = identity)."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(maps), batch):
            xb = torch.from_numpy(maps[i : i + batch]).float() / 255.0
            if tta is not None:
                xb = dihedral(xb, tta)
            out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out)
