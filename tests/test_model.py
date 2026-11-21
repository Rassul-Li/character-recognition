"""Model tests: hand-derived gradients vs. finite differences, the two read-out
rules vs. their definitions, and the invariance properties they should have."""

import os
import tempfile
import unittest

import numpy as np

from lsi import conv
from lsi.data import embed_on_canvas, shift
from lsi.model import LSIFilterBank, softmax, softmax_cross_entropy


def make_model(readout, kernel=5, canvas=12, K=4, seed=0, mode="full"):
    m = LSIFilterBank(kernel_size=kernel, canvas=canvas, readout=readout, n_classes=K,
                      init_scale=0.5, seed=seed, dtype=np.float64, mode=mode)
    m.b = np.random.default_rng(seed + 1).standard_normal(K)
    return m


def numeric_grad(f, param, idx, eps=1e-6):
    """Central difference of scalar f() with respect to param[idx]."""
    old = param[idx]
    param[idx] = old + eps
    fp = f()
    param[idx] = old - eps
    fm = f()
    param[idx] = old
    return (fp - fm) / (2 * eps)


class TestSoftmaxCrossEntropy(unittest.TestCase):
    def test_value_and_gradient(self):
        rng = np.random.default_rng(0)
        s, y = rng.standard_normal((5, 4)), rng.integers(0, 4, 5)
        loss, ds = softmax_cross_entropy(s, y)
        self.assertAlmostEqual(loss, -np.mean(np.log(softmax(s)[np.arange(5), y])))
        for idx in [(0, 0), (2, 3), (4, 1)]:
            num = numeric_grad(lambda: softmax_cross_entropy(s, y)[0], s, idx)
            self.assertAlmostEqual(ds[idx], num, places=7)

    def test_stable_for_large_scores(self):
        loss, ds = softmax_cross_entropy(np.array([[1000.0, 0.0], [0.0, 1000.0]]), np.array([0, 0]))
        self.assertTrue(np.isfinite(loss) and np.all(np.isfinite(ds)))
        self.assertAlmostEqual(loss, 500.0)


class TestGradients(unittest.TestCase):
    """Compare backward() against central finite differences of the loss."""

    def check(self, readout, kernel, canvas, weight_decay, mode="full"):
        model = make_model(readout, kernel, canvas, mode=mode)
        rng = np.random.default_rng(42)
        x = rng.standard_normal((6, canvas, canvas))
        y = rng.integers(0, model.n_classes, 6)
        _, dh, db = model.loss_and_grad(x, y, weight_decay)
        f = lambda: model.loss_and_grad(x, y, weight_decay)[0]

        for k in range(model.n_classes):
            self.assertAlmostEqual(db[k], numeric_grad(f, model.b, k), places=6)
        # A random sample of filter taps (all classes).
        flat = rng.choice(model.h.size, size=40, replace=False)
        for i in flat:
            idx = np.unravel_index(i, model.h.shape)
            self.assertAlmostEqual(dh[idx], numeric_grad(f, model.h, idx), places=6,
                                   msg=f"dh{idx} readout={readout} kernel={kernel}")

    def test_center_gradients(self):
        for kernel, canvas in [(5, 12), (12, 12), ((3, 6), 10)]:
            for wd in (0.0, 0.1):
                with self.subTest(kernel=kernel, wd=wd):
                    self.check("center", kernel, canvas, wd)

    def test_max_gradients(self):
        for mode in ("full", "valid"):
            for kernel, canvas in [(5, 12), (12, 12), ((3, 6), 10)]:
                for wd in (0.0, 0.1):
                    with self.subTest(mode=mode, kernel=kernel, wd=wd):
                        self.check("max", kernel, canvas, wd, mode)


class TestReadouts(unittest.TestCase):
    def test_center_samples_the_filter_output(self):
        x = np.random.default_rng(0).standard_normal((3, 13, 13))
        for mode in ("full", "valid"):
            with self.subTest(mode=mode):
                model = make_model("center", kernel=5, canvas=13, mode=mode)
                y = model.filter_outputs(x)
                m0, n0 = model.center
                np.testing.assert_allclose(model.forward(x), y[:, :, m0, n0] + model.b, atol=1e-10)

    def test_mode_sets_map_size(self):
        self.assertEqual(make_model("max", kernel=5, canvas=12, mode="full").output_shape, (16, 16))
        self.assertEqual(make_model("max", kernel=5, canvas=12, mode="valid").output_shape, (8, 8))

    def test_max_is_peak_of_filter_output(self):
        model = make_model("max", kernel=5, canvas=13)
        x = np.random.default_rng(0).standard_normal((3, 13, 13))
        y = model.filter_outputs(x)
        np.testing.assert_allclose(model.forward(x), y.max(axis=(2, 3)) + model.b, atol=1e-10)

    def test_full_size_center_is_logistic_regression(self):
        # 28x28 kernel on a 48x48 canvas, center readout: s = W x_digit + b exactly.
        model = LSIFilterBank(kernel_size=28, canvas=48, readout="center", mode="valid",
                              init_scale=1.0, dtype=np.float64)
        digits = np.random.default_rng(0).random((4, 28, 28))
        x = embed_on_canvas(digits, 48)
        self.assertEqual(model.center, (10, 10))
        W = model.h.reshape(10, -1)
        np.testing.assert_allclose(model.forward(x), digits.reshape(4, -1) @ W.T + model.b, atol=1e-10)

    def test_bad_input_size(self):
        with self.assertRaises(ValueError):
            make_model("max", canvas=12).forward(np.zeros((2, 10, 10)))


class TestInvariance(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = embed_on_canvas(rng.random((5, 10, 10)), 30)  # small "digits", lots of room

    def test_max_readout_is_shift_invariant(self):
        # "full" mode: exact for any shift that keeps the 10x10 digit inside the
        # 30x30 canvas (the digit starts at offset 10, so up to +-10).
        model = make_model("max", kernel=8, canvas=30)
        s0 = model.forward(self.x)
        for dy, dx in [(3, 0), (0, -4), (5, 5), (-6, 2), (10, -10), (-10, 10)]:
            with self.subTest(shift=(dy, dx)):
                np.testing.assert_allclose(model.forward(shift(self.x, dy, dx)), s0, atol=1e-10)

    def test_center_readout_is_not_shift_invariant(self):
        model = make_model("center", kernel=10, canvas=30)
        s0 = model.forward(self.x)
        self.assertGreater(np.abs(model.forward(shift(self.x, 3, 0)) - s0).max(), 1e-3)

    def test_gain_scales_filter_outputs(self):
        # Linearity: x -> a x scales every filter output (and score minus b) by a.
        model = make_model("max", kernel=8, canvas=30)
        a = 3.0
        np.testing.assert_allclose(model.forward(a * self.x) - model.b,
                                   a * (model.forward(self.x) - model.b), atol=1e-10)


class TestTrainingSmoke(unittest.TestCase):
    def test_gradient_descent_reduces_loss(self):
        # Two synthetic "classes": a bar and a ring, at random positions.
        rng = np.random.default_rng(0)
        bar = np.zeros((6, 6)); bar[:, 2:4] = 1
        ring = np.ones((6, 6)); ring[1:5, 1:5] = 0
        xs, ys = [], []
        for i in range(40):
            c = i % 2
            xs.append(shift(embed_on_canvas([bar, ring][c], 16), *rng.integers(-4, 5, 2)))
            ys.append(c)
        x, y = np.array(xs), np.array(ys)
        for readout in ("center", "max"):
            with self.subTest(readout=readout):
                model = LSIFilterBank(kernel_size=6, canvas=16, readout=readout, n_classes=2, dtype=np.float64)
                first = model.loss_and_grad(x, y)[0]
                for _ in range(100):
                    loss, dh, db = model.loss_and_grad(x, y)
                    model.h -= 0.5 * dh
                    model.b -= 0.5 * db
                self.assertLess(loss, 0.5 * first)
                if readout == "max":
                    self.assertEqual(model.accuracy(x, y), 1.0)


class TestPersistence(unittest.TestCase):
    def test_save_load_roundtrip(self):
        model = make_model("max", kernel=(3, 4), canvas=11)
        x = np.random.default_rng(0).standard_normal((2, 11, 11))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.npz")
            model.save(p)
            loaded = LSIFilterBank.load(p)
        self.assertEqual((loaded.kh, loaded.kw, loaded.readout, loaded.mode), (3, 4, "max", "full"))
        np.testing.assert_array_equal(loaded.forward(x), model.forward(x))


if __name__ == "__main__":
    unittest.main()
