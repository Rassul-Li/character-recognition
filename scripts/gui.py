"""Interactive view of the LSI recognizer pipeline, stage by stage.

    1 input x  ->  2 filters h_k  ->  3 outputs y_k = x * h_k  ->  4 scores s_k  ->  5 decision

Controls: test-digit index (slider, or Left/Right keys, R = random), shift dx / dy,
read-out rule (center / max). Each read-out uses its own trained filter bank.

Usage:
    python scripts/gui.py                     # uses checkpoints/{center,max}.npz
    python scripts/gui.py --center A.npz --max B.npz

Train the checkpoints first with scripts/train.py. If one is missing, a quick
1-epoch model is trained and cached instead (about a minute for "max").
"""

from __future__ import annotations

import argparse
import os
import sys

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
    def __init__(self, models: dict[str, LSIFilterBank], test, readout="max", index=0, dx=0, dy=0):
        self.models, self.test = models, test
        self.readout = readout
        self.index, self.dx, self.dy = index, dx, dy
        self._build()
        self.set_readout(self.readout)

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
        self.ax_in.set_title("canvas 48×48 · box = patch read for ĉ", fontsize=9, color="#555")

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
        self.r_read.on_clicked(self.set_readout)
        fig.canvas.mpl_connect("key_press_event", self._on_key)

    # ---- interaction -----------------------------------------------------

    def _on_key(self, event):
        n = len(self.test)
        if event.key == "right":
            self.s_idx.set_val(min(n - 1, self.index + 1))
        elif event.key == "left":
            self.s_idx.set_val(max(0, self.index - 1))
        elif event.key in ("r", "R"):
            self._random()

    def _random(self):
        self.s_idx.set_val(int(np.random.default_rng().integers(len(self.test))))

    def _set(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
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

    def update(self):
        model = self.models[self.readout]
        x = shift(self.test.x[self.index], self.dy, self.dx)
        label = int(self.test.y[self.index])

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
        color = OK if pred == label else BAD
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
            t.set_color("black" if k == label else "#777")

        # 5 decision.
        verdict = "✓" if pred == label else "✗"
        self.dec_text.set_text(f"ĉ = {pred}   true {label}   {verdict}")
        self.dec_text.set_color(color)
        self.fig.canvas.draw_idle()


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
    p.add_argument("--snapshot", help="save a screenshot of the maximized window to this path and exit")
    args = p.parse_args()

    data = load_dataset()
    models = {
        "center": load_or_train(args.center, "center", data, args.quick_epochs),
        "max": load_or_train(args.max, "max", data, args.quick_epochs),
    }
    view = PipelineView(models, data.test, args.readout, args.index, args.dx, args.dy)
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
