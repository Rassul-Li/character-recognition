"""MNIST loading and preprocessing.

Pipeline:  download IDX files -> parse -> normalize to [0, 1] -> embed each
28x28 digit at the center of a larger zero canvas -> train/val/test split.

The canvas gives shifted digits room to move without leaving the image, so
shifting the input is an exact translation and not a crop.

Only the standard library (urllib, gzip) and NumPy are used.
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from dataclasses import dataclass

import numpy as np

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# Mirrors tried in order (the original yann.lecun.com host is unreliable).
MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

MNIST_SIZE = 28

# IDX type codes -> NumPy dtypes (big-endian on disk).
_IDX_DTYPES = {
    0x08: np.dtype(np.uint8),
    0x09: np.dtype(np.int8),
    0x0B: np.dtype(">i2"),
    0x0C: np.dtype(">i4"),
    0x0D: np.dtype(">f4"),
    0x0E: np.dtype(">f8"),
}


# --------------------------------------------------------------------------
# Download and parse
# --------------------------------------------------------------------------

def download_mnist(root: str = DEFAULT_ROOT, verbose: bool = True) -> dict[str, str]:
    """Download the four MNIST files into `root` if missing. Returns their paths."""
    os.makedirs(root, exist_ok=True)
    paths = {}
    for key, fname in MNIST_FILES.items():
        path = os.path.join(root, fname)
        if not os.path.exists(path):
            _download_with_mirrors(fname, path, verbose)
        paths[key] = path
    return paths


def _download_with_mirrors(fname: str, dest: str, verbose: bool) -> None:
    errors = []
    for base in MNIST_MIRRORS:
        url = base + fname
        try:
            if verbose:
                print(f"downloading {url}")
            tmp = dest + ".part"
            req = urllib.request.Request(url, headers={"User-Agent": "lsi-mnist-loader"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                f.write(resp.read())
            os.replace(tmp, dest)
            return
        except Exception as exc:  # try the next mirror
            errors.append(f"{url}: {exc}")
    raise RuntimeError("could not download " + fname + ":\n  " + "\n  ".join(errors))


def read_idx(path: str) -> np.ndarray:
    """Parse an IDX file (optionally gzipped) into a NumPy array.

    IDX header: two zero bytes, a type-code byte, a byte giving the number of
    dimensions, then one big-endian uint32 per dimension, then the raw data.
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    zero, type_code, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or type_code not in _IDX_DTYPES:
        raise ValueError(f"{path}: not a valid IDX file")
    shape = struct.unpack(">" + "I" * ndim, raw[4 : 4 + 4 * ndim])
    dtype = _IDX_DTYPES[type_code]
    data = np.frombuffer(raw, dtype=dtype, offset=4 + 4 * ndim)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"{path}: expected {np.prod(shape)} values, found {data.size}")
    return data.reshape(shape).astype(dtype.newbyteorder("="))


def load_mnist_raw(root: str = DEFAULT_ROOT, download: bool = True) -> dict[str, np.ndarray]:
    """Return the raw MNIST arrays: uint8 images (N, 28, 28) and uint8 labels (N,)."""
    if download:
        paths = download_mnist(root)
    else:
        paths = {k: os.path.join(root, f) for k, f in MNIST_FILES.items()}
    return {k: read_idx(p) for k, p in paths.items()}


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------

def normalize(images: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [0, 1]. Background stays exactly 0, so zero
    padding is the same as more background."""
    return images.astype(np.float32) / 255.0


def embed_on_canvas(images: np.ndarray, canvas: int = 48) -> np.ndarray:
    """Place each (H, W) image at the center of a zero (canvas, canvas) array.

    Works on a single image (H, W) or a batch (N, H, W).
    """
    h, w = images.shape[-2:]
    if canvas < max(h, w):
        raise ValueError(f"canvas {canvas} is smaller than the image ({h}x{w})")
    top, left = (canvas - h) // 2, (canvas - w) // 2
    out = np.zeros(images.shape[:-2] + (canvas, canvas), dtype=images.dtype)
    out[..., top : top + h, left : left + w] = images
    return out


def shift(images: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate images by an integer (dy, dx) with zero fill (no wrap-around).

    Positive dy moves content down and positive dx moves it right. Content
    shifted past the edge is lost, so the shift is an exact translation only
    while the digit stays inside the canvas.
    """
    dy, dx = int(dy), int(dx)
    out = np.zeros_like(images)
    H, W = images.shape[-2:]
    if abs(dy) >= H or abs(dx) >= W:
        return out
    src_y = slice(max(0, -dy), H - max(0, dy))
    dst_y = slice(max(0, dy), H - max(0, -dy))
    src_x = slice(max(0, -dx), W - max(0, dx))
    dst_x = slice(max(0, dx), W - max(0, -dx))
    out[..., dst_y, dst_x] = images[..., src_y, src_x]
    return out


# --------------------------------------------------------------------------
# Dataset assembly
# --------------------------------------------------------------------------

@dataclass
class Split:
    x: np.ndarray  # float32 (N, canvas, canvas)
    y: np.ndarray  # int64 (N,)

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class MNISTData:
    train: Split
    val: Split
    test: Split
    canvas: int


def train_val_split(x: np.ndarray, y: np.ndarray, n_val: int, seed: int = 0):
    """Random split of (x, y) into (train, val), with a fixed seed so it can be reproduced."""
    if not 0 <= n_val < len(y):
        raise ValueError(f"n_val must be in [0, {len(y)}), got {n_val}")
    perm = np.random.default_rng(seed).permutation(len(y))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return Split(x[train_idx], y[train_idx]), Split(x[val_idx], y[val_idx])


def _to_canvas(images_u8: np.ndarray, canvas: int, chunk: int = 10000) -> np.ndarray:
    """normalize + embed_on_canvas, written straight into one float32 array, in chunks."""
    out = np.empty(images_u8.shape[:-2] + (canvas, canvas), dtype=np.float32)
    for i in range(0, len(images_u8), chunk):
        out[i : i + chunk] = embed_on_canvas(normalize(images_u8[i : i + chunk]), canvas)
    return out


def load_dataset(
    canvas: int = 48,
    n_val: int = 5000,
    seed: int = 0,
    root: str = DEFAULT_ROOT,
    download: bool = True,
) -> MNISTData:
    """Load MNIST as normalized digits centered on a (canvas x canvas) zero canvas.

    The 60k training set is split into train / val (n_val examples held out).
    The official 10k test set is the test split.
    """
    raw = load_mnist_raw(root, download=download)
    # Split the compact uint8 images first, then build each float canvas once.
    # This keeps peak memory close to the size of the final arrays.
    train_u8, val_u8 = train_val_split(raw["train_images"], raw["train_labels"].astype(np.int64), n_val, seed)
    train = Split(_to_canvas(train_u8.x, canvas), train_u8.y)
    val = Split(_to_canvas(val_u8.x, canvas), val_u8.y)
    x_test = _to_canvas(raw["test_images"], canvas)
    y_test = raw["test_labels"].astype(np.int64)
    return MNISTData(train=train, val=val, test=Split(x_test, y_test), canvas=canvas)


if __name__ == "__main__":
    data = load_dataset()
    for name in ("train", "val", "test"):
        s = getattr(data, name)
        counts = np.bincount(s.y, minlength=10)
        print(f"{name:5s}: x {s.x.shape} {s.x.dtype}, range [{s.x.min():.1f}, {s.x.max():.1f}], "
              f"class counts {counts.tolist()}")
