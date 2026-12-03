"""Train an LSI filter bank on MNIST and save it as a checkpoint.

    python scripts/train.py --readout max                 # -> checkpoints/max.npz
    python scripts/train.py --readout center              # -> checkpoints/center.npz
    python scripts/train.py --readout max --kernel 14     # -> checkpoints/max_k14.npz
    python scripts/train.py --readout max --no-recenter   # old behaviour: filters may drift

The checkpoint holds the best-by-validation filters, the training config, the
per-epoch history and the final test accuracy.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lsi.data import load_dataset
from lsi.model import LSIFilterBank
from lsi.train import TrainConfig, save_checkpoint, train


def default_path(readout: str, kernel: int) -> str:
    name = readout if kernel == 28 else f"{readout}_k{kernel}"
    return os.path.join(ROOT, "checkpoints", name + ".npz")


def main(argv=None):
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readout", choices=["center", "max"], required=True)
    p.add_argument("--kernel", type=int, default=28, help="filter size (square)")
    p.add_argument("--mode", choices=["full", "valid"], default="full", help="extent of the output map")
    p.add_argument("--canvas", type=int, default=48)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--momentum", type=float, default=d.momentum)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--no-recenter", dest="recenter", action="store_false",
                   help="max read-out: don't re-center the filters after each epoch")
    p.add_argument("--out", help="checkpoint path (default: checkpoints/<readout>[_k<kernel>].npz)")
    args = p.parse_args(argv)

    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                         momentum=args.momentum, weight_decay=args.weight_decay, seed=args.seed,
                         recenter=args.recenter)
    out = args.out or default_path(args.readout, args.kernel)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    data = load_dataset(canvas=args.canvas)
    model = LSIFilterBank(args.kernel, args.canvas, args.readout, mode=args.mode, seed=args.seed)
    print(f"{model}\n{config}\ntrain {len(data.train)}  val {len(data.val)}  test {len(data.test)}  -> {out}")

    hist = train(model, data.train, data.val, config, checkpoint=out)
    test_acc = model.accuracy(data.test.x, data.test.y)
    save_checkpoint(model, out, config, hist, best_epoch=hist["best_epoch"], test_acc=test_acc)
    print(f"best epoch {hist['best_epoch']}  val acc {hist['best_val_acc']:.4f}  "
          f"test acc {test_acc:.4f}  ({hist['total_seconds'] / 60:.1f} min)  saved {out}")


if __name__ == "__main__":
    main()