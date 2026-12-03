r"""The LSI recognizer: a filter bank, a read-out rule, and a softmax loss.

    y_k = x \star h_k                (LSI: one learned impulse response per class)
    s_k = R{y_k} + b_k               (read-out + per-class offset)
    c   = argmax_k s_k               (decision)

Read-out rules (`readout=`):

* "center": s_k = y_k[m0, n0] + b_k. The output is sampled at a fixed location,
  as in a matched-filter receiver that knows the symbol time. With a
  full-size kernel this is the inner product <x, h_k>, so the model is
  exactly multinomial logistic regression on pixels.
* "max": s_k = max_{m,n} y_k[m, n] + b_k. The output map is searched for its
  peak, as in a matched-filter detector for an unknown delay. The max removes
  location, so integer shifts of the input (that stay inside the canvas) do
  not change the scores.

The filter-output map is computed with conv `mode=` "valid" (the kernel only
visits positions fully inside the canvas) or "full" (every position with any
overlap; the canvas is zero-padded by kh-1 / kw-1). Output pixel (m, n) sees the
patch xp[m:m+kh, n:n+kw] of the (mode-padded) input xp. The mode only matters
for the "max" read-out. "full" keeps the whole response in view, so any shift
that keeps the digit inside the canvas translates the map without cropping it,
and the max is then exactly invariant. With "valid", peaks can move in or out of
the cropped map.

Gradients are derived by hand (no autograd). With g = dL/ds:

    dL/db_k = sum_n g[n, k]
    dL/dh_k = sum_n g[n, k] * x_n[m*:m*+kh, n*:n*+kw]

where (m*, n*) is the sampled location: the fixed center for "center", and
the location of the peak of y_k for "max". The second case is a subgradient of
the max, the same rule max-pooling uses in a CNN.

Centering ("max" only). Translating the pattern inside h_k does not change s_k
under the max read-out: the peak just moves with it. So the loss has no
preference for where in the kernel a pattern sits. Each pattern forms wherever
the early peaks landed, drifts, and loses whatever crosses the kernel border.
`recenter()` shifts every filter so its energy centroid sits at the kernel
center. That leaves the scores unchanged (up to the cropped-off border content)
and is applied after every training epoch (TrainConfig.recenter).
"""

from __future__ import annotations

import numpy as np

from lsi import conv

READOUTS = ("center", "max")


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------

def softmax(s: np.ndarray) -> np.ndarray:
    z = s - s.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_cross_entropy(s: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean cross-entropy of scores s (N, K) against integer labels y (N,).

    Returns (loss, dL/ds). Softmax is only used to give training a smooth
    objective. Inference uses argmax of s directly.
    """
    N = s.shape[0]
    z = s - s.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -log_p[np.arange(N), y].mean()
    grad = np.exp(log_p)
    grad[np.arange(N), y] -= 1.0
    return float(loss), grad / N


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class LSIFilterBank:
    """K learned 2D impulse responses + a read-out rule + per-class offsets.

    Parameters
    ----------
    kernel_size : int or (kh, kw). Size of each impulse response.
    canvas      : int or (H, W). Input image size (the padded canvas).
    readout     : "center" or "max".
    mode        : "full" (default) or "valid". Extent of the filter-output map (see module doc).
    n_classes   : number of filters K.
    init_scale  : std of the random normal initialization of h.
    """

    def __init__(
        self,
        kernel_size=28,
        canvas=48,
        readout: str = "max",
        mode: str = "full",
        n_classes: int = 10,
        init_scale: float = 0.01,
        seed: int = 0,
        dtype=np.float32,
    ):
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.kh, self.kw = _pair(kernel_size)
        self.H, self.W = _pair(canvas)
        if self.kh > self.H or self.kw > self.W:
            raise ValueError("kernel larger than canvas")
        if mode not in ("valid", "full"):
            raise ValueError(f"mode must be 'valid' or 'full', got {mode!r}")
        self.readout = readout
        self.mode = mode
        self.n_classes = n_classes
        rng = np.random.default_rng(seed)
        self.h = (init_scale * rng.standard_normal((n_classes, self.kh, self.kw))).astype(dtype)
        self.b = np.zeros(n_classes, dtype=dtype)

    # ---- geometry --------------------------------------------------------

    @property
    def output_shape(self) -> tuple[int, int]:
        return conv.output_shape(self.H, self.W, self.kh, self.kw, self.mode)

    @property
    def center(self) -> tuple[int, int]:
        """Index into the filter-output map whose input patch is centered on the
        canvas. For a 28x28 kernel on a 48x48 canvas in "valid" mode this is
        (10, 10), the patch that exactly covers the embedded digit."""
        (pt, _), (pl, _) = conv.mode_padding(self.kh, self.kw, self.mode)
        return (self.H - self.kh) // 2 + pt, (self.W - self.kw) // 2 + pl

    # ---- forward ---------------------------------------------------------

    def filter_outputs(self, x: np.ndarray) -> np.ndarray:
        """The LSI part alone: y_k = x \\star h_k, shape (N, K, Ho, Wo)."""
        x = self._check_input(x)
        return self._correlate(x)

    def forward(self, x: np.ndarray, return_cache: bool = False):
        """Scores s (N, K). With return_cache=True also returns what backward() needs."""
        x = self._check_input(x)
        if self.readout == "center":
            # Only one output pixel is needed: <patch at center, h_k>.
            m0, n0 = (self.H - self.kh) // 2, (self.W - self.kw) // 2   # canvas coordinates
            patch = x[:, m0 : m0 + self.kh, n0 : n0 + self.kw]          # (N, kh, kw)
            s = np.tensordot(patch, self.h, axes=([1, 2], [1, 2]))       # (N, K)
            cache = {"x": x, "patch": patch}
        else:
            y = self._correlate(x)                                        # (N, K, Ho, Wo)
            N, K, Ho, Wo = y.shape
            flat = y.reshape(N, K, Ho * Wo)
            idx = flat.argmax(axis=2)                                     # (N, K)
            s = np.take_along_axis(flat, idx[..., None], axis=2)[..., 0]
            cache = {"x": x, "peak": np.unravel_index(idx, (Ho, Wo))}
        s = s + self.b
        return (s, cache) if return_cache else s

    def scores(self, x: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        x = self._check_input(x)
        return np.concatenate([self.forward(x[i : i + batch_size]) for i in range(0, len(x), batch_size)])

    def predict(self, x: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        return self.scores(x, batch_size).argmax(axis=1)

    def accuracy(self, x: np.ndarray, y: np.ndarray, batch_size: int = 1000) -> float:
        return float((self.predict(x, batch_size) == y).mean())

    # ---- backward --------------------------------------------------------

    def backward(self, ds: np.ndarray, cache: dict) -> tuple[np.ndarray, np.ndarray]:
        """Given dL/ds (N, K), return (dL/dh (K, kh, kw), dL/db (K,))."""
        db = ds.sum(axis=0)
        if self.readout == "center":
            # Every class samples the same patch: dh_k = sum_n ds[n,k] * patch_n.
            dh = np.tensordot(ds, cache["patch"], axes=([0], [0]))
        else:
            # Each (n, k) samples the patch under its own peak.
            patches = conv.extract_patches(cache["x"], self.kh, self.kw, self.mode)  # (N, Ho, Wo, kh, kw) view
            mi, ni = cache["peak"]                                                   # each (N, K)
            n_idx = np.arange(ds.shape[0])[:, None]
            gathered = patches[n_idx, mi, ni]                                        # (N, K, kh, kw)
            dh = np.einsum("nk,nkij->kij", ds, gathered)
        return dh.astype(self.h.dtype, copy=False), db.astype(self.b.dtype, copy=False)

    def loss_and_grad(self, x: np.ndarray, y: np.ndarray, weight_decay: float = 0.0):
        """Mean cross-entropy + (weight_decay / 2) * ||h||^2.

        The offsets b are not decayed. Returns (loss, dh, db).
        """
        s, cache = self.forward(x, return_cache=True)
        loss, ds = softmax_cross_entropy(s, y)
        dh, db = self.backward(ds, cache)
        if weight_decay:
            loss += 0.5 * weight_decay * float(np.sum(self.h.astype(np.float64) ** 2))
            dh = dh + weight_decay * self.h
        return loss, dh, db

    # ---- centering -------------------------------------------------------

    def recenter(self, *like: np.ndarray) -> np.ndarray:
        """Shift each h_k (in place, integer shift, zero fill) so that its energy
        centroid sits at the kernel center. Arrays in `like` with h's shape (e.g. the
        momentum buffer) get the same shifts, so the optimizer state stays aligned.

        Only meaningful for the "max" read-out (see module doc). For "center" the
        position of the pattern is part of the model, so this raises.
        Returns the applied shifts, shape (K, 2) as (rows, cols).
        """
        if self.readout != "max":
            raise ValueError("recenter() only applies to the 'max' read-out")
        e = self.h.astype(np.float64) ** 2
        tot = e.sum(axis=(1, 2)) + 1e-30
        r = (e.sum(axis=2) * np.arange(self.kh)).sum(axis=1) / tot
        c = (e.sum(axis=1) * np.arange(self.kw)).sum(axis=1) / tot
        shifts = np.stack([np.rint((self.kh - 1) / 2 - r), np.rint((self.kw - 1) / 2 - c)], axis=1).astype(int)
        for a in (self.h, *like):
            for k, (dr, dc) in enumerate(shifts):
                a[k] = _shift2d(a[k], dr, dc)
        return shifts

    # ---- persistence -----------------------------------------------------

    def save(self, path: str, **extra) -> None:
        """Save filters, offsets and configuration to an .npz file (extra arrays/metadata allowed)."""
        np.savez(path, h=self.h, b=self.b, readout=self.readout, mode=self.mode,
                 canvas=np.array([self.H, self.W]), **extra)

    @classmethod
    def load(cls, path: str) -> "LSIFilterBank":
        with np.load(path, allow_pickle=False) as f:
            h, b = f["h"], f["b"]
            model = cls(kernel_size=h.shape[1:], canvas=tuple(f["canvas"]), readout=str(f["readout"]),
                        mode=str(f["mode"]) if "mode" in f else "valid",
                        n_classes=h.shape[0], dtype=h.dtype)
            model.h, model.b = h.copy(), b.copy()
        return model

    # ---- misc ------------------------------------------------------------

    def _correlate(self, x: np.ndarray) -> np.ndarray:
        # FFT is much faster for large "full" maps. im2col is faster for "valid".
        if self.mode == "full":
            return conv.correlate2d_fft(x, self.h, "full")
        return conv.correlate2d(x, self.h, "valid")

    def _check_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.ndim == 2:
            x = x[None]
        if x.shape[-2:] != (self.H, self.W):
            raise ValueError(f"expected inputs of size {(self.H, self.W)}, got {x.shape[-2:]}")
        return x

    def __repr__(self) -> str:
        return (f"LSIFilterBank(K={self.n_classes}, kernel={self.kh}x{self.kw}, "
                f"canvas={self.H}x{self.W}, readout={self.readout!r}, mode={self.mode!r})")


def _shift2d(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Translate a 2D array by (dr, dc) pixels, zero fill."""
    out = np.zeros_like(a)
    H, W = a.shape
    out[max(dr, 0) : H + min(dr, 0), max(dc, 0) : W + min(dc, 0)] = \
        a[max(-dr, 0) : H + min(-dr, 0), max(-dc, 0) : W + min(-dc, 0)]
    return out


def _pair(v) -> tuple[int, int]:
    if np.isscalar(v):
        return int(v), int(v)
    a, b = v
    return int(a), int(b)