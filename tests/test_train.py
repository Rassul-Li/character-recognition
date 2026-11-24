"""Training-loop tests on a tiny synthetic problem (no MNIST needed)."""

import os
import tempfile
import unittest

import numpy as np

from lsi.data import Split, embed_on_canvas, shift
from lsi.model import LSIFilterBank
from lsi.train import TrainConfig, cosine_lr, load_history, train


def toy_data(n, seed):
    """Bars vs. rings at random positions on a 16x16 canvas."""
    rng = np.random.default_rng(seed)
    bar = np.zeros((6, 6)); bar[:, 2:4] = 1
    ring = np.ones((6, 6)); ring[1:5, 1:5] = 0
    y = rng.integers(0, 2, n)
    x = np.array([shift(embed_on_canvas([bar, ring][c], 16), *rng.integers(-4, 5, 2)) for c in y])
    return Split(x.astype(np.float32), y)


class TestSchedule(unittest.TestCase):
    def test_cosine_endpoints(self):
        self.assertAlmostEqual(cosine_lr(0, 100, 0.1, 0.0), 0.1)
        self.assertAlmostEqual(cosine_lr(50, 100, 0.1, 0.0), 0.05)
        self.assertAlmostEqual(cosine_lr(100, 100, 0.1, 0.01), 0.01)


class TestTrain(unittest.TestCase):
    def test_learns_and_checkpoints(self):
        tr, va = toy_data(200, 0), toy_data(60, 1)
        model = LSIFilterBank(6, 16, "max", n_classes=2)
        cfg = TrainConfig(epochs=4, batch_size=32, lr=0.1)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.npz")
            hist = train(model, tr, va, cfg, checkpoint=path, log=lambda *_: None)
            loaded = LSIFilterBank.load(path)
            stored = load_history(path)

        self.assertEqual(hist["epoch"], [1, 2, 3, 4])
        self.assertLess(hist["train_loss"][-1], hist["train_loss"][0])
        self.assertGreaterEqual(hist["best_val_acc"], 0.95)
        # The model ends on its best-epoch weights, and that is what was saved.
        self.assertAlmostEqual(model.accuracy(va.x, va.y), hist["best_val_acc"])
        np.testing.assert_array_equal(loaded.h, model.h)
        np.testing.assert_allclose(stored["val_acc"], hist["val_acc"])
        self.assertEqual(stored["config"]["lr"], 0.1)
        self.assertEqual(stored["best_epoch"], hist["best_epoch"])

    def test_reproducible(self):
        tr, va = toy_data(64, 0), toy_data(16, 1)
        cfg = TrainConfig(epochs=2, batch_size=16)
        a = LSIFilterBank(6, 16, "center", n_classes=2)
        b = LSIFilterBank(6, 16, "center", n_classes=2)
        train(a, tr, va, cfg, log=lambda *_: None)
        train(b, tr, va, cfg, log=lambda *_: None)
        np.testing.assert_array_equal(a.h, b.h)


if __name__ == "__main__":
    unittest.main()
