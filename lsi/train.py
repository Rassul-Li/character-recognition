"""Training loop: mini-batch SGD with momentum, L2 weight decay, a cosine
learning-rate schedule, and checkpointing of the best filters (by validation
accuracy) as .npz. For the "max" read-out the filters are re-centered in the
kernel after every epoch (see LSIFilterBank.recenter for why).

Training a conv layer is choosing impulse responses: each step moves h_k along
the negative gradient, which is a weighted sum of input patches (see model.py).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from lsi.model import LSIFilterBank, softmax_cross_entropy


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 128
    lr: float = 0.2
    lr_min: float = 0.0             # cosine schedule decays lr -> lr_min over all steps
    momentum: float = 0.9
    weight_decay: float = 1e-4
    seed: int = 0
    recenter: bool = True           # "max" only: re-center filters in the kernel after every epoch


def cosine_lr(step: int, total: int, lr: float, lr_min: float) -> float:
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * step / max(total, 1)))


def train(model: LSIFilterBank, train_split, val_split, config: TrainConfig,
          checkpoint: str | None = None, log=print) -> dict:
    """Train `model` in place. Returns the history dict.

    After every epoch the validation accuracy is measured. If it is the best so
    far and `checkpoint` is given, the model is saved there (with the config and
    history). When training ends, the model is restored to its best-epoch weights.
    """
    rng = np.random.default_rng(config.seed)
    n = len(train_split)
    steps_per_epoch = math.ceil(n / config.batch_size)
    total = config.epochs * steps_per_epoch
    vh, vb = np.zeros_like(model.h), np.zeros_like(model.b)

    hist = {k: [] for k in ("epoch", "lr", "train_loss", "train_acc", "val_acc", "seconds")}
    best = {"val_acc": -1.0, "epoch": 0, "h": model.h.copy(), "b": model.b.copy()}
    step = 0
    t_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(n)
        loss_sum = correct = seen = 0
        for i in range(0, n, config.batch_size):
            idx = perm[i : i + config.batch_size]
            x, y = train_split.x[idx], train_split.y[idx]
            lr = cosine_lr(step, total, config.lr, config.lr_min)

            s, cache = model.forward(x, return_cache=True)
            loss, ds = softmax_cross_entropy(s, y)
            dh, db = model.backward(ds, cache)
            if config.weight_decay:
                dh = dh + config.weight_decay * model.h

            vh = config.momentum * vh - lr * dh
            vb = config.momentum * vb - lr * db
            model.h += vh
            model.b += vb

            loss_sum += loss * len(idx)
            correct += int((s.argmax(axis=1) == y).sum())
            seen += len(idx)
            step += 1

        if config.recenter and model.readout == "max":
            model.recenter(vh)          # shift the momentum with the filters

        val_acc = model.accuracy(val_split.x, val_split.y)
        secs = time.perf_counter() - t0
        for k, v in zip(hist, (epoch, lr, loss_sum / seen, correct / seen, val_acc, secs)):
            hist[k].append(v)

        improved = val_acc > best["val_acc"]
        if improved:
            best.update(val_acc=val_acc, epoch=epoch, h=model.h.copy(), b=model.b.copy())
            if checkpoint:
                save_checkpoint(model, checkpoint, config, hist, best_epoch=epoch)
        log(f"epoch {epoch:3d}/{config.epochs}  lr {lr:.4f}  loss {loss_sum / seen:.4f}  "
            f"train acc {correct / seen:.4f}  val acc {val_acc:.4f}  {secs:5.1f}s"
            + ("  *" if improved else ""))

    model.h, model.b = best["h"], best["b"]
    hist["best_epoch"] = best["epoch"]
    hist["best_val_acc"] = best["val_acc"]
    hist["total_seconds"] = time.perf_counter() - t_start
    if checkpoint:  # rewrite so the stored history covers every epoch
        save_checkpoint(model, checkpoint, config, hist, best_epoch=best["epoch"])
    return hist


def save_checkpoint(model: LSIFilterBank, path: str, config: TrainConfig, hist: dict,
                    best_epoch: int, **extra) -> None:
    per_epoch = {f"hist_{k}": np.asarray(v) for k, v in hist.items() if isinstance(v, list)}
    model.save(path, config=json.dumps(asdict(config)), best_epoch=best_epoch, **per_epoch, **extra)


def load_history(path: str) -> dict:
    """Per-epoch history and config stored in a checkpoint written by train()."""
    with np.load(path, allow_pickle=False) as f:
        out = {k[5:]: f[k] for k in f.files if k.startswith("hist_")}
        if "config" in f.files:
            out["config"] = json.loads(str(f["config"]))
        if "best_epoch" in f.files:
            out["best_epoch"] = int(f["best_epoch"])
        for k in ("test_acc",):
            if k in f.files:
                out[k] = float(f[k])
    return out