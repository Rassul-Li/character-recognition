"""Interactive view of the LSI recognizer pipeline, stage by stage.

    1 input x  ->  2 filters h_k  ->  3 outputs y_k = x * h_k  ->  4 scores s_k  ->  5 decision

Controls: test-digit index (slider, or Left/Right keys, R = random), shift dx / dy,
read-out rule (center / max). Each read-out uses its own trained filter bank.

Draw mode (button or D): write your own digit on the input canvas with the mouse
(left-drag = ink, right-drag = erase). It goes through exactly the same pipeline as
a test digit, shift sliders included, and updates live while you draw.
C = clear, N = normalize (MNIST-style: scale into a 20x20 box, centre of mass at
the canvas centre; the dashed box shows that target). Picking a test digit again
leaves draw mode.

Usage:
    python scripts/gui.py                     # uses checkpoints/{center,max}.npz
    python scripts/gui.py --center A.npz --max B.npz
    python scripts/gui.py --draw              # start in draw mode

Train the checkpoints first with scripts/train.py. If one is missing, a quick
1-epoch model is trained and cached instead (about a minute for "max").
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib

matplotlib.rcParams["toolbar"] = "None"
for _k in [k for k in matplotlib.rcParams if k.startswith("keymap.")]:
    matplotlib.rcParams[_k] = []          # no default key bindings (s = save dialog etc.)
matplotlib.rcParams["keymap.fullscreen"] = ["f"]
matplotlib.rcParams["keymap.quit"] = ["q", "escape"]

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons, Slider

from lsi.data import load_dataset, shift
from lsi.model import LSIFilterBank
from lsi.train import TrainConfig, train

CKPT_DIR = os.path.join(ROOT, "checkpoints")
MAX_SHIFT = 10            # digit stays inside the 48x48 canvas for |shift| <= 10
OK, BAD, NEUTRAL = "#1f6fd1", "#d1361f", "#9a9a9a"
MINE = "#7b3fbf"          # prediction colour for a hand-drawn digit (no true label)
LIVE_INTERVAL = 0.12      # s between full pipeline refreshes while a stroke is drawn


# --------------------------------------------------------------------------
# Hand-drawn input
# --------------------------------------------------------------------------

class DrawPad:
    """A digit drawn with the mouse, on the same canvas the test digits live on.

    Strokes are stored as polylines in canvas pixel coordinates (pixel centres at
    integers, as in imshow) and rasterized with a round, soft brush on an SS-times
    supersampled grid. image() box-averages that down to the canvas, giving a smooth
    grayscale digit in [0, 1] like the dataset's.
    """

    SS = 8                # supersampling factor
    RADIUS = 1.2          # ink brush radius, canvas px (MNIST strokes are ~2-3 px wide)
    ERASE_RADIUS = 3.0    # eraser radius, canvas px
    BOX = 20              # MNIST convention: digit fits a 20x20 box ...

    def __init__(self, shape):
        self.H, self.W = shape
        self.ink = np.zeros((self.H * self.SS, self.W * self.SS), np.float32)
        self.strokes: list[tuple[bool, list[tuple[float, float]]]] = []   # (erase, points)

    def image(self) -> np.ndarray:
        S = self.SS
        return self.ink.reshape(self.H, S, self.W, S).mean(axis=(1, 3))

    def empty(self) -> bool:
        return float(self.image().max()) < 0.05

    def clear(self):
        self.strokes.clear()
        self.ink[:] = 0

    def begin(self, p, erase=False):
        self.strokes.append((erase, [p]))
        self._segment(p, p, erase)

    def extend(self, p):
        erase, pts = self.strokes[-1]
        self._segment(pts[-1], p, erase)
        pts.append(p)

    def normalize(self):
        """... and its centre of mass sits at the canvas centre (where test digits sit)."""
        pts = np.array([p for erase, ps in self.strokes if not erase for p in ps], float)
        if self.empty() or not len(pts):
            return
        centre = np.array([(self.H - 1) / 2, (self.W - 1) / 2])
        extent = float((pts.max(0) - pts.min(0)).max())
        k = (self.BOX - 2 * self.RADIUS) / extent if extent > 1 else 1.0   # brush adds 2r
        com = self._com()
        self._transform(lambda p: (p - com) * k + centre)
        d = centre - self._com()            # brush width doesn't scale: fix the residual
        self._transform(lambda p: p + d)

    # ---- internals -------------------------------------------------------

    def _com(self) -> np.ndarray:
        img = self.image()
        total = img.sum()
        return np.array([(img.sum(1) * np.arange(self.H)).sum() / total,
                         (img.sum(0) * np.arange(self.W)).sum() / total])

    def _transform(self, f):
        self.strokes = [(e, [tuple(f(np.asarray(p, float))) for p in ps]) for e, ps in self.strokes]
        self.ink[:] = 0
        for erase, ps in self.strokes:
            for a, b in zip(ps, ps[1:] or ps):
                self._segment(a, b, erase)

    def _segment(self, a, b, erase):
        """Paint (or erase) a capsule from a to b on the supersampled grid."""
        S = self.SS
        r = (self.ERASE_RADIUS if erase else self.RADIUS) * S
        a = (np.asarray(a, float) + 0.5) * S
        b = (np.asarray(b, float) + 0.5) * S
        lo = np.maximum(np.floor(np.minimum(a, b) - r - S), 0).astype(int)
        hi = np.minimum(np.ceil(np.maximum(a, b) + r + S), self.ink.shape).astype(int)
        if (hi <= lo).any():
            return
        rr, cc = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]] + 0.5
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 == 0 else np.clip(((rr - a[0]) * ab[0] + (cc - a[1]) * ab[1]) / L2, 0, 1)
        dist = np.hypot(rr - a[0] - t * ab[0], cc - a[1] - t * ab[1])
        cov = np.clip((r - dist) / S + 0.5, 0, 1)        # ~1 canvas px soft edge
        patch = self.ink[lo[0]:hi[0], lo[1]:hi[1]]
        if erase:
            np.minimum(patch, 1 - cov, out=patch, casting="unsafe")
        else:
            np.maximum(patch, cov, out=patch, casting="unsafe")


def _shift_direction(shape):
    """Sign of the move shift(x, dy=+1, dx=+1) makes, so strokes drawn on a shifted
    view land at the right spot in the un-shifted drawing."""
    probe = np.zeros(shape)
    probe[shape[0] // 2, shape[1] // 2] = 1
    m, n = np.unravel_index(np.argmax(shift(probe, 1, 1)), shape)
    return (1 if m >= shape[0] // 2 else -1), (1 if n >= shape[1] // 2 else -1)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def load_or_train(path: str, readout: str, data, epochs: int) -> LSIFilterBank:
    if os.path.exists(path):
        model = LSIFilterBank.load(path)
        if model.readout != readout:
            raise ValueError(f"{path} holds a {model.readout!r} model, expected {readout!r}")
        return model
    print(f"{path} not found: quick-training a {readout!r} model "
          f"(run scripts/train.py for the full one) ...", flush=True)
    model = LSIFilterBank(28, data.canvas, readout)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    train(model, data.train, data.val, TrainConfig(epochs=epochs), checkpoint=path)
    return model


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

class PipelineView:
    def __init__(self, models: dict[str, LSIFilterBank], test, readout="max", index=0, dx=0, dy=0,
                 drawing=False):
        self.models, self.test = models, test
        self.readout = readout
        self.index, self.dx, self.dy = index, dx, dy
        self.drawing = drawing                  # input = hand-drawn digit instead of test digit
        self.pad = DrawPad(test.x.shape[1:])
        self._shift_dir = _shift_direction(test.x.shape[1:])
        self._stroke = None                     # None | "ink" | "erase" while a mouse button is held
        self._gap = False                       # pointer left the canvas mid-stroke
        self._t_last = 0.0
        self._build()
        self.set_readout(self.readout)
        if drawing:
            self.set_drawing(True)

    # ---- layout ----------------------------------------------------------

    def _build(self):
        fig = self.fig = plt.figure(num="LSI character recognition: pipeline", facecolor="white")
        # Columns: input | gap | filters (2) | gap | outputs (2) | gap | scores
        gs = fig.add_gridspec(5, 9, left=0.02, right=0.985, top=0.93, bottom=0.17,
                              width_ratios=[2.0, 0.35, 1, 1, 0.35, 1, 1, 0.35, 1.9],
                              wspace=0.08, hspace=0.22)
        self.gs = gs

        self.ax_in = fig.add_subplot(gs[1:4, 0])
        self.ax_h = [fig.add_subplot(gs[k // 2, 2 + k % 2]) for k in range(10)]
        self.ax_y = [fig.add_subplot(gs[k // 2, 5 + k % 2]) for k in range(10)]
        self.ax_s = fig.add_subplot(gs[0:4, 8])
        self.ax_dec = fig.add_subplot(gs[4, 8])

        for ax in [self.ax_in, *self.ax_h, *self.ax_y]:
            ax.set_xticks([]); ax.set_yticks([])
        self.ax_dec.axis("off")

        H, W = self.test.x.shape[1:]
        self.im_in = self.ax_in.imshow(np.zeros((H, W)), cmap="gray_r", vmin=0, vmax=1)
        self.rect = Rectangle((0, 0), 1, 1, fill=False, lw=2)
        self.ax_in.add_patch(self.rect)
        B = DrawPad.BOX                         # where a normalized drawing goes (draw mode only)
        self.guide = Rectangle(((W - 1) / 2 - B / 2, (H - 1) / 2 - B / 2), B, B, fill=False,
                               ls="--", lw=1, ec="#aaa", visible=False)
        self.ax_in.add_patch(self.guide)
        self._set_input_title()

        self.im_h, self.im_y, self.mark = [], [], []
        for k in range(10):
            self.im_h.append(self.ax_h[k].imshow(np.zeros((2, 2)), cmap="RdBu_r"))
            self.ax_h[k].set_title(f"h{k}", fontsize=9, pad=2)
            self.im_y.append(self.ax_y[k].imshow(np.zeros((2, 2)), cmap="RdBu_r"))
            self.ax_y[k].set_title(f"y{k}", fontsize=9, pad=2)
            (m,) = self.ax_y[k].plot([], [], marker="o", ms=7, mfc="none", mew=1.8, ls="none")
            self.mark.append(m)

        self.bars = self.ax_s.barh(np.arange(10), np.zeros(10), color=NEUTRAL)
        self.ax_s.set_yticks(np.arange(10))
        self.ax_s.set_ylim(9.6, -0.6)
        self.ax_s.axvline(0, color="#333", lw=0.8)
        self.ax_s.tick_params(labelsize=10)
        for side in ("top", "right"):
            self.ax_s.spines[side].set_visible(False)

        self.ax_dec.text(0.5, 0.78, "5  decision  ĉ = argmaxₖ sₖ", ha="center", va="center",
                         fontsize=12, fontweight="bold", transform=self.ax_dec.transAxes)
        self.dec_text = self.ax_dec.text(0.5, 0.35, "", ha="center", va="center", fontsize=26,
                                         fontweight="bold", transform=self.ax_dec.transAxes)

        # Stage headers above each block, and arrows between blocks.
        def header(cols, text):
            box = gs[0, cols].get_position(fig)
            fig.text((box.x0 + box.x1) / 2, 0.965, text, ha="center", va="center", fontsize=12,
                     fontweight="bold")
        header(0, "1  input  x[m,n]")
        header(slice(2, 4), "2  impulse responses  hₖ")
        header(slice(5, 7), "3  filter outputs  yₖ = x ⋆ hₖ")
        header(8, "4  scores  sₖ = R{yₖ} + bₖ")
        box = gs[0, 8].get_position(fig)
        fig.text((box.x0 + box.x1) / 2, 0.94, "bold label = true class", ha="center", va="center",
                 fontsize=9, color="#555")
        for col in (1, 4, 7):
            box = gs[2, col].get_position(fig)
            fig.text((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2, "→", ha="center", va="center",
                     fontsize=22, color="#777")

        # Controls strip.
        n = len(self.test)
        self.s_idx = Slider(fig.add_axes([0.08, 0.095, 0.42, 0.025]), "test digit", 0, n - 1,
                            valinit=self.index, valstep=1, valfmt="%d")
        self.b_prev = Button(fig.add_axes([0.08, 0.045, 0.045, 0.035]), "◀ prev")
        self.b_next = Button(fig.add_axes([0.13, 0.045, 0.045, 0.035]), "next ▶")
        self.b_rand = Button(fig.add_axes([0.18, 0.045, 0.06, 0.035]), "random (R)")
        self.b_zero = Button(fig.add_axes([0.25, 0.045, 0.07, 0.035]), "reset shift")
        self.b_draw = Button(fig.add_axes([0.33, 0.045, 0.07, 0.035]), "✎ draw (D)",
                             color="#efe6f8", hovercolor="#dccbf0")
        self.b_clear = Button(fig.add_axes([0.405, 0.045, 0.05, 0.035]), "clear (C)")
        self.b_norm = Button(fig.add_axes([0.46, 0.045, 0.07, 0.035]), "normalize (N)")
        self.s_dx = Slider(fig.add_axes([0.60, 0.095, 0.22, 0.025]), "shift dx", -MAX_SHIFT, MAX_SHIFT,
                           valinit=self.dx, valstep=1, valfmt="%+d")
        self.s_dy = Slider(fig.add_axes([0.60, 0.050, 0.22, 0.025]), "shift dy", -MAX_SHIFT, MAX_SHIFT,
                           valinit=self.dy, valstep=1, valfmt="%+d")
        ax_r = fig.add_axes([0.88, 0.035, 0.09, 0.09])
        ax_r.set_title("read-out R", fontsize=10)
        self.r_read = RadioButtons(ax_r, ["max", "center"], active=["max", "center"].index(self.readout))
        for sl in (self.s_idx, self.s_dx, self.s_dy):
            sl.label.set_fontsize(10)

        self.s_idx.on_changed(lambda v: self._set(index=int(v)))
        self.s_dx.on_changed(lambda v: self._set(dx=int(v)))
        self.s_dy.on_changed(lambda v: self._set(dy=int(v)))
        self.b_prev.on_clicked(lambda _: self.s_idx.set_val(max(0, self.index - 1)))
        self.b_next.on_clicked(lambda _: self.s_idx.set_val(min(n - 1, self.index + 1)))
        self.b_rand.on_clicked(lambda _: self._random())
        self.b_zero.on_clicked(lambda _: (self.s_dx.set_val(0), self.s_dy.set_val(0)))
        self.b_draw.on_clicked(lambda _: self.set_drawing(not self.drawing))
        self.b_clear.on_clicked(lambda _: self.clear_drawing())
        self.b_norm.on_clicked(lambda _: self.normalize_drawing())
        self.r_read.on_clicked(self.set_readout)
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        fig.canvas.mpl_connect("button_press_event", self._on_press)
        fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        fig.canvas.mpl_connect("button_release_event", self._on_release)

    def _set_input_title(self):
        if self.drawing:
            self.ax_in.set_title("draw here · left-drag ink · right-drag erase · ┅ = 20×20 target",
                                 fontsize=9, color=MINE)
        else:
            self.ax_in.set_title("canvas 48×48 · box = patch read for ĉ", fontsize=9, color="#555")

    # ---- interaction -----------------------------------------------------

    def _on_key(self, event):
        n = len(self.test)
        if event.key == "right":
            self.s_idx.set_val(min(n - 1, self.index + 1))
        elif event.key == "left":
            self.s_idx.set_val(max(0, self.index - 1))
        elif event.key in ("r", "R"):
            self._random()
        elif event.key in ("d", "D"):
            self.set_drawing(not self.drawing)
        elif event.key in ("c", "C"):
            self.clear_drawing()
        elif event.key in ("n", "N"):
            self.normalize_drawing()

    def _random(self):
        self.s_idx.set_val(int(np.random.default_rng().integers(len(self.test))))

    def _set(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        if "index" in kw and self.drawing:
            self.set_drawing(False)             # picking a test digit leaves draw mode
        else:
            self.update()

    # ---- draw mode -------------------------------------------------------

    def set_drawing(self, on: bool):
        self.drawing = bool(on)
        self._stroke = None
        self.b_draw.label.set_text("▣ test set (D)" if self.drawing else "✎ draw (D)")
        self.guide.set_visible(self.drawing)
        self._set_input_title()
        self.update()

    def clear_drawing(self):
        self.pad.clear()
        self.set_drawing(True)

    def normalize_drawing(self):
        self.pad.normalize()
        self.set_drawing(True)

    def _pad_point(self, event):
        """Mouse position -> point in the un-shifted drawing (the view shows it shifted)."""
        sy, sx = self._shift_dir
        return (event.ydata - sy * self.dy, event.xdata - sx * self.dx)

    def _on_press(self, event):
        if (not self.drawing or event.inaxes is not self.ax_in or event.xdata is None
                or event.button not in (1, 3)):
            return
        self._stroke = "erase" if event.button == 3 else "ink"
        self._gap = False
        self.pad.begin(self._pad_point(event), erase=self._stroke == "erase")
        self.update()

    def _on_motion(self, event):
        if self._stroke is None:
            return
        if event.inaxes is not self.ax_in or event.xdata is None:
            self._gap = True                    # don't join the exit and re-entry points
            return
        p = self._pad_point(event)
        if self._gap:
            self.pad.begin(p, erase=self._stroke == "erase")
            self._gap = False
        else:
            self.pad.extend(p)
        if time.perf_counter() - self._t_last >= LIVE_INTERVAL:
            self.update()                       # full pipeline, throttled
        else:
            self.im_in.set_data(self._input()[0])
            self.fig.canvas.draw_idle()

    def _on_release(self, event):
        if self._stroke is not None:
            self._stroke = None
            self.update()

    def set_readout(self, readout: str):
        self.readout = readout
        model = self.models[readout]
        vmax = float(np.abs(model.h).max())
        for k in range(10):
            self.im_h[k].set_data(model.h[k])
            self.im_h[k].set_clim(-vmax, vmax)
        self.update()

    # ---- redraw ----------------------------------------------------------

    def _input(self):
        """(x, true label or None): the canvas fed to the pipeline, shift applied."""
        if self.drawing:
            base = self.pad.image().astype(self.test.x.dtype)
            return shift(base, self.dy, self.dx), None
        return shift(self.test.x[self.index], self.dy, self.dx), int(self.test.y[self.index])

    def update(self):
        model = self.models[self.readout]
        x, label = self._input()

        y = model.filter_outputs(x)[0]                  # (K, Ho, Wo)
        s = model.forward(x)[0]                         # (K,)
        pred = int(s.argmax())
        if self.readout == "center":
            locs = [model.center] * 10
        else:
            locs = [np.unravel_index(y[k].argmax(), y[k].shape) for k in range(10)]

        # 1 input + the patch the predicted class's read-out looked at.
        self.im_in.set_data(x)
        (pt, _), (pl, _) = _padding(model)
        m, n = locs[pred]
        color = MINE if label is None else OK if pred == label else BAD
        self.rect.set_bounds(n - pl - 0.5, m - pt - 0.5, model.kw, model.kh)
        self.rect.set_edgecolor(color)

        # 3 filter outputs, one shared color scale, read-out location marked.
        vmax = float(np.abs(y).max()) or 1.0
        for k in range(10):
            self.im_y[k].set_data(y[k])
            self.im_y[k].set_extent((-0.5, y.shape[2] - 0.5, y.shape[1] - 0.5, -0.5))
            self.im_y[k].set_clim(-vmax, vmax)
            mk, nk = locs[k]
            self.mark[k].set_data([nk], [mk])
            self.mark[k].set_color(color if k == pred else "#222")
            for sp in self.ax_y[k].spines.values():
                sp.set_color(color if k == pred else "#bbb")
                sp.set_linewidth(3 if k == pred else 0.8)

        # 4 scores.
        for k, bar in enumerate(self.bars):
            bar.set_width(s[k])
            bar.set_color(color if k == pred else NEUTRAL)
        lo, hi = min(0.0, s.min()), max(0.0, s.max())
        pad = 0.08 * (hi - lo or 1.0)
        self.ax_s.set_xlim(lo - pad, hi + pad)
        for k, t in enumerate(self.ax_s.get_yticklabels()):
            t.set_fontweight("bold" if k == label else "normal")
            t.set_color("black" if k == label or label is None else "#777")

        # 5 decision.
        if label is None and self.pad.empty():
            self.dec_text.set_text("draw a digit")
            self.dec_text.set_color(NEUTRAL)
        else:
            if label is None:
                self.dec_text.set_text(f"ĉ = {pred}")
            else:
                verdict = "✓" if pred == label else "✗"
                self.dec_text.set_text(f"ĉ = {pred}   true {label}   {verdict}")
            self.dec_text.set_color(color)
        self.fig.canvas.draw_idle()
        self._t_last = time.perf_counter()


def _padding(model):
    from lsi.conv import mode_padding
    return mode_padding(model.kh, model.kw, model.mode)


def maximize(fig):
    """Fill the screen (maximized window, title bar kept) on any common backend."""
    mng = fig.canvas.manager
    win = getattr(mng, "window", None)
    try:
        win.state("zoomed")                    # Tk on Windows
        return
    except Exception:
        pass
    try:
        win.attributes("-zoomed", True)        # Tk on Linux
        return
    except Exception:
        pass
    try:
        win.showMaximized()                    # Qt
        return
    except Exception:
        pass
    mng.full_screen_toggle()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--center", default=os.path.join(CKPT_DIR, "center.npz"))
    p.add_argument("--max", default=os.path.join(CKPT_DIR, "max.npz"))
    p.add_argument("--quick-epochs", type=int, default=1, help="epochs if a checkpoint must be trained")
    p.add_argument("--readout", choices=["max", "center"], default="max")
    p.add_argument("--index", type=int, default=0, help="initial test digit")
    p.add_argument("--dx", type=int, default=0)
    p.add_argument("--dy", type=int, default=0)
    p.add_argument("--draw", action="store_true", help="start in draw mode")
    p.add_argument("--snapshot", help="save a screenshot of the maximized window to this path and exit")
    args = p.parse_args()

    data = load_dataset()
    models = {
        "center": load_or_train(args.center, "center", data, args.quick_epochs),
        "max": load_or_train(args.max, "max", data, args.quick_epochs),
    }
    view = PipelineView(models, data.test, args.readout, args.index, args.dx, args.dy, args.draw)
    maximize(view.fig)

    if args.snapshot:
        def snap():
            view.fig.savefig(args.snapshot, dpi=view.fig.dpi)
            print(f"saved {args.snapshot} ({view.fig.canvas.get_width_height()} px)")
            plt.close(view.fig)
        timer = view.fig.canvas.new_timer(interval=1500)
        timer.single_shot = True
        timer.add_callback(snap)
        timer.start()
    plt.show()


if __name__ == "__main__":
    main()