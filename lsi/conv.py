r"""2D correlation and convolution: the LSI core.

CNN layers compute *cross-correlation*

    y[m, n] = sum_{i, j} x[m + i, n + j] h[i, j],

which is convolution with the flipped kernel h[-i, -j], so it is still a
linear shift-invariant system. This module provides three implementations
that must agree:

* `correlate2d_direct`: nested Python loops, a literal transcription of
  the sum above. Slow, used only as the reference in the tests.
* `correlate2d`: sliding windows ("im2col"): every kh x kw patch is
  gathered and multiplied against the kernels with a single tensordot.
* `correlate2d_fft`: via the 2D DFT. With enough zero padding this is
  linear correlation. With `circular=True` it deliberately uses an
  N x N DFT with *no* padding, so the output wraps around (the
  circular-convolution theorem).

Output modes (for linear correlation of an H x W input with a kh x kw kernel):

* "valid": only positions where the kernel lies fully inside the input,
  output (H - kh + 1, W - kw + 1).
* "full":  every position with any overlap, output (H + kh - 1, W + kw - 1).
  Equivalent to padding x with kh-1 / kw-1 zeros on every side.
* "same":  output (H, W). Output (m, n) is the kernel *center*
  (at index ((kh-1)//2, (kw-1)//2)) placed over input pixel (m, n).

Shapes: `x` is (H, W) or a batch (N, H, W); `h` is (kh, kw) or a bank
(K, kh, kw). The output is (N, K, Ho, Wo), with the N and/or K axis dropped
when the matching input was 2D.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MODES = ("valid", "full", "same")


# --------------------------------------------------------------------------
# Shape helpers
# --------------------------------------------------------------------------

def _as_batches(x: np.ndarray, h: np.ndarray):
    x = np.asarray(x)
    h = np.asarray(h)
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be (H, W) or (N, H, W), got shape {x.shape}")
    if h.ndim not in (2, 3):
        raise ValueError(f"h must be (kh, kw) or (K, kh, kw), got shape {h.shape}")
    squeeze_n, squeeze_k = x.ndim == 2, h.ndim == 2
    return x.reshape((-1,) + x.shape[-2:]), h.reshape((-1,) + h.shape[-2:]), squeeze_n, squeeze_k


def _unbatch(y: np.ndarray, squeeze_n: bool, squeeze_k: bool) -> np.ndarray:
    if squeeze_k:
        y = y[:, 0]
    if squeeze_n:
        y = y[0]
    return y


def mode_padding(kh: int, kw: int, mode: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Zero padding ((top, bottom), (left, right)) that turns `mode` into a
    'valid' correlation of the padded input."""
    if mode == "valid":
        return (0, 0), (0, 0)
    if mode == "full":
        return (kh - 1, kh - 1), (kw - 1, kw - 1)
    if mode == "same":
        return ((kh - 1) // 2, kh // 2), ((kw - 1) // 2, kw // 2)
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def output_shape(H: int, W: int, kh: int, kw: int, mode: str) -> tuple[int, int]:
    (pt, pb), (pl, pr) = mode_padding(kh, kw, mode)
    Ho, Wo = H + pt + pb - kh + 1, W + pl + pr - kw + 1
    if Ho < 1 or Wo < 1:
        raise ValueError(f"kernel {kh}x{kw} is larger than input {H}x{W} for mode {mode!r}")
    return Ho, Wo


def pad_for_mode(x: np.ndarray, kh: int, kw: int, mode: str) -> np.ndarray:
    """Zero-pad the last two axes of x as required by `mode`."""
    (pt, pb), (pl, pr) = mode_padding(kh, kw, mode)
    if pt == pb == pl == pr == 0:
        return x
    pad = [(0, 0)] * (x.ndim - 2) + [(pt, pb), (pl, pr)]
    return np.pad(x, pad)


def extract_patches(x: np.ndarray, kh: int, kw: int, mode: str = "valid") -> np.ndarray:
    """All kh x kw input patches: shape (..., Ho, Wo, kh, kw).

    patches[..., m, n, :, :] is the block of (padded) input that the kernel
    sees when output pixel (m, n) is computed. This is also d y[m, n] / d h,
    which the model's gradients need. Returns a read-only strided view (no copy).
    """
    xp = pad_for_mode(np.asarray(x), kh, kw, mode)
    return sliding_window_view(xp, (kh, kw), axis=(-2, -1))


# --------------------------------------------------------------------------
# Reference: direct nested loops
# --------------------------------------------------------------------------

def correlate2d_direct(x: np.ndarray, h: np.ndarray, mode: str = "valid") -> np.ndarray:
    """Literal y[m, n] = sum_{i,j} x[m+i, n+j] h[i, j] (after mode padding). Slow."""
    xb, hb, sn, sk = _as_batches(x, h)
    _, kh, kw = hb.shape
    Ho, Wo = output_shape(xb.shape[1], xb.shape[2], kh, kw, mode)
    xp = pad_for_mode(xb, kh, kw, mode)
    y = np.zeros((xb.shape[0], hb.shape[0], Ho, Wo), dtype=np.result_type(xb, hb, np.float32))
    for b in range(xb.shape[0]):
        for k in range(hb.shape[0]):
            for m in range(Ho):
                for n in range(Wo):
                    acc = 0.0
                    for i in range(kh):
                        for j in range(kw):
                            acc += xp[b, m + i, n + j] * hb[k, i, j]
                    y[b, k, m, n] = acc
    return _unbatch(y, sn, sk)


def correlate2d_circular_direct(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Reference circular correlation on an H x W torus:
    y[m, n] = sum_{i,j} x[(m+i) mod H, (n+j) mod W] h[i, j]. Output is (H, W)."""
    xb, hb, sn, sk = _as_batches(x, h)
    N, H, W = xb.shape
    K, kh, kw = hb.shape
    if kh > H or kw > W:
        raise ValueError("kernel larger than input for circular correlation")
    y = np.zeros((N, K, H, W), dtype=np.result_type(xb, hb, np.float32))
    for i in range(kh):
        for j in range(kw):
            # x shifted so that position (m, n) holds x[(m+i) % H, (n+j) % W]
            rolled = np.roll(xb, shift=(-i, -j), axis=(1, 2))
            y += rolled[:, None] * hb[None, :, i, j, None, None]
    return _unbatch(y, sn, sk)


# --------------------------------------------------------------------------
# Fast: sliding window / im2col
# --------------------------------------------------------------------------

def correlate2d(
    x: np.ndarray, h: np.ndarray, mode: str = "valid", max_chunk_bytes: int = 256 * 2**20
) -> np.ndarray:
    """2D correlation via sliding windows + tensordot ("im2col").

    The batch is processed in chunks so the gathered patch matrix stays under
    `max_chunk_bytes`.
    """
    xb, hb, sn, sk = _as_batches(x, h)
    N, H, W = xb.shape
    K, kh, kw = hb.shape
    Ho, Wo = output_shape(H, W, kh, kw, mode)
    dtype = np.result_type(xb, hb, np.float32)
    per_example = Ho * Wo * kh * kw * dtype.itemsize
    chunk = max(1, int(max_chunk_bytes // max(per_example, 1)))
    y = np.empty((N, K, Ho, Wo), dtype=dtype)
    for s in range(0, N, chunk):
        patches = extract_patches(xb[s : s + chunk], kh, kw, mode)  # (n, Ho, Wo, kh, kw)
        out = np.tensordot(patches, hb, axes=([3, 4], [1, 2]))       # (n, Ho, Wo, K)
        y[s : s + chunk] = out.transpose(0, 3, 1, 2)
    return _unbatch(y, sn, sk)


# --------------------------------------------------------------------------
# Fast: 2D DFT
# --------------------------------------------------------------------------

def correlate2d_fft(
    x: np.ndarray, h: np.ndarray, mode: str = "valid", circular: bool = False
) -> np.ndarray:
    r"""2D correlation computed with the DFT.

    Correlation theorem (real h):  y = x \star h  <->  Y = X . conj(H).

    * circular=False: x and h are zero-padded to (H+kh-1, W+kw-1), which is
      enough that the circular result equals the linear "full" correlation.
      The requested `mode` is then cropped out of it.
    * circular=True: both are taken on the H x W grid with no extra padding.
      The result is circular correlation on a torus (wrap-around at the
      edges). `mode` is ignored and the output is (H, W).
    """
    xb, hb, sn, sk = _as_batches(x, h)
    N, H, W = xb.shape
    K, kh, kw = hb.shape
    dtype = np.result_type(xb, hb, np.float32)

    if circular:
        if kh > H or kw > W:
            raise ValueError("kernel larger than input for circular correlation")
        X = np.fft.rfft2(xb, s=(H, W))
        Hf = np.fft.rfft2(hb, s=(H, W))
        y = np.fft.irfft2(X[:, None] * np.conj(Hf)[None], s=(H, W))
        return _unbatch(y.astype(dtype, copy=False), sn, sk)

    Ho, Wo = output_shape(H, W, kh, kw, mode)
    P, Q = H + kh - 1, W + kw - 1
    # Full linear correlation y_full[t] = sum_i x[t - (kh-1) + i] h[i] equals the
    # linear convolution of x with the flipped kernel, which a size-P DFT gives
    # exactly (no aliasing because P >= H + kh - 1).
    X = np.fft.rfft2(xb, s=(P, Q))
    Hf = np.fft.rfft2(hb[:, ::-1, ::-1], s=(P, Q))
    y_full = np.fft.irfft2(X[:, None] * Hf[None], s=(P, Q))

    # Crop the requested mode out of "full".
    (pt, _), (pl, _) = mode_padding(kh, kw, mode)
    r0, c0 = (kh - 1) - pt, (kw - 1) - pl
    y = y_full[:, :, r0 : r0 + Ho, c0 : c0 + Wo]
    return _unbatch(np.ascontiguousarray(y, dtype=dtype), sn, sk)


# --------------------------------------------------------------------------
# Convolution (true, flipped-kernel) for completeness
# --------------------------------------------------------------------------

def convolve2d(x: np.ndarray, h: np.ndarray, mode: str = "valid", method: str = "im2col"):
    """True 2D convolution y[m, n] = sum x[i, j] h[m-i, n-j], computed as
    correlation with the kernel flipped in both axes.

    method: "im2col" (sliding windows) or "fft".
    """
    hf = np.asarray(h)[..., ::-1, ::-1]
    if method == "fft":
        return correlate2d_fft(x, hf, mode)
    return correlate2d(x, hf, mode)
