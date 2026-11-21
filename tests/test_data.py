"""Data pipeline tests. These use small synthetic IDX files and never touch the network."""

import gzip
import os
import struct
import tempfile
import unittest

import numpy as np

from lsi import data


def write_idx(path, arr):
    arr = np.asarray(arr, dtype=np.uint8)
    header = struct.pack(">HBB", 0, 0x08, arr.ndim) + struct.pack(">" + "I" * arr.ndim, *arr.shape)
    with gzip.open(path, "wb") as f:
        f.write(header + arr.tobytes())


class TestIDX(unittest.TestCase):
    def test_roundtrip(self):
        arr = np.random.default_rng(0).integers(0, 256, size=(5, 28, 28), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.gz")
            write_idx(p, arr)
            np.testing.assert_array_equal(data.read_idx(p), arr)

    def test_rejects_garbage(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad")
            with open(p, "wb") as f:
                f.write(b"\x01\x02\x03\x04garbage")
            with self.assertRaises(ValueError):
                data.read_idx(p)

    def test_load_dataset_offline(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d:
            write_idx(os.path.join(d, data.MNIST_FILES["train_images"]), rng.integers(0, 256, (100, 28, 28)))
            write_idx(os.path.join(d, data.MNIST_FILES["train_labels"]), rng.integers(0, 10, 100))
            write_idx(os.path.join(d, data.MNIST_FILES["test_images"]), rng.integers(0, 256, (20, 28, 28)))
            write_idx(os.path.join(d, data.MNIST_FILES["test_labels"]), rng.integers(0, 10, 20))
            ds = data.load_dataset(canvas=40, n_val=10, root=d, download=False)
        self.assertEqual(ds.train.x.shape, (90, 40, 40))
        self.assertEqual(ds.val.x.shape, (10, 40, 40))
        self.assertEqual(ds.test.x.shape, (20, 40, 40))
        self.assertEqual(ds.train.x.dtype, np.float32)
        self.assertEqual(ds.train.y.dtype, np.int64)
        self.assertLessEqual(ds.train.x.max(), 1.0)
        self.assertGreaterEqual(ds.train.x.min(), 0.0)


class TestPreprocessing(unittest.TestCase):
    def test_normalize(self):
        x = np.array([[0, 255], [51, 102]], dtype=np.uint8)
        np.testing.assert_allclose(data.normalize(x), [[0, 1], [0.2, 0.4]], atol=1e-7)

    def test_embed_centers_and_preserves_content(self):
        img = np.random.default_rng(0).random((2, 28, 28)).astype(np.float32)
        out = data.embed_on_canvas(img, 48)
        self.assertEqual(out.shape, (2, 48, 48))
        np.testing.assert_array_equal(out[:, 10:38, 10:38], img)
        self.assertEqual(out.sum(), img.sum())

    def test_embed_rejects_small_canvas(self):
        with self.assertRaises(ValueError):
            data.embed_on_canvas(np.zeros((28, 28)), 20)

    def test_split_is_disjoint_and_reproducible(self):
        x = np.arange(50).reshape(50, 1, 1).astype(np.float32)
        y = np.arange(50)
        tr1, va1 = data.train_val_split(x, y, 10, seed=3)
        tr2, va2 = data.train_val_split(x, y, 10, seed=3)
        np.testing.assert_array_equal(va1.y, va2.y)
        self.assertEqual(len(tr1), 40)
        self.assertEqual(set(tr1.y) | set(va1.y), set(range(50)))
        self.assertFalse(set(tr1.y) & set(va1.y))


class TestShift(unittest.TestCase):
    def test_shift_moves_content(self):
        x = np.zeros((10, 10))
        x[4, 5] = 1.0
        y = data.shift(x, 2, -3)
        self.assertEqual(y[6, 2], 1.0)
        self.assertEqual(y.sum(), 1.0)

    def test_no_wraparound(self):
        x = np.zeros((10, 10))
        x[9, 9] = 1.0
        self.assertEqual(data.shift(x, 1, 0).sum(), 0.0)

    def test_shift_inverts_while_inside(self):
        x = data.embed_on_canvas(np.ones((3, 28, 28)), 48)
        np.testing.assert_array_equal(data.shift(data.shift(x, 7, -9), -7, 9), x)

    def test_huge_shift_gives_zeros(self):
        self.assertEqual(data.shift(np.ones((5, 5)), 5, 0).sum(), 0.0)


if __name__ == "__main__":
    unittest.main()
