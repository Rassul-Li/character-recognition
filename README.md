# character-recognition

Recognizing handwritten digits with a strictly linear shift-invariant (LSI) system: a bank of
learned 2D filters (the "conv layer" of a CNN, with nothing else) followed by an argmax decision.
Built with NumPy and Matplotlib only.

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt         # numpy + matplotlib, plus pytest
python -m lsi.data                          # downloads MNIST into data/ and prints a summary
pytest                                      # or: python -m unittest discover -s tests -t .
```

## Training

```bash
python scripts/train.py --readout center    # ~10 s  -> checkpoints/center.npz
python scripts/train.py --readout max       # ~16 min -> checkpoints/max.npz
python scripts/train.py --readout max --kernel 14   # -> checkpoints/max_k14.npz
```

Mini-batch SGD (batch 128, momentum 0.9), L2 weight decay 1e-4 on the filters, lr 0.2 with
cosine decay, 15 epochs. Validation accuracy is measured after every epoch, and the best epoch's
filters are kept. Each checkpoint stores the filters, the config, the per-epoch history and the test
accuracy (`lsi.train.load_history(path)`). Logs from the runs below are in `logs/` (not committed).

Results (28×28 filters, 48×48 canvas):

| Read-out | best epoch | val acc | test acc | test acc, digit shifted dx = 2 / 4 / 6 / 10 px |
|----------|-----------:|--------:|---------:|-------------------------------------------|
| center   | 14 | 92.22% | 92.60% | 66.5% / 24.8% / 8.6% / 9.8% |
| max      |  5 | 95.20% | 95.51% | 95.5% / 95.5% / 95.5% / 95.5% |

The center read-out is logistic regression on pixels and lands where logistic regression usually
does on MNIST. The max read-out is exactly shift-invariant and also more accurate on centered
digits: the max lets each filter match its best-aligned position, so the bank tolerates the small
position jitter already present in MNIST.

## Pipeline viewer

```bash
python scripts/gui.py          # opens maximized; F toggles full screen, Q/Esc quits
```

Shows every stage for one test digit: input x → filters h_k → filter outputs y_k (read-out point
marked) → scores s_k → decision. Controls: digit index (slider, ←/→, R = random), shift dx/dy, and
read-out rule (center / max). It loads `checkpoints/center.npz` and `checkpoints/max.npz`. If either
is missing, it trains a 1-epoch stand-in and caches it.

## Layout

| Path | Contents |
|------|----------|
| `lsi/data.py` | MNIST download + IDX parsing, normalization, centering on a zero-padded canvas, train/val/test split, integer `shift` |
| `lsi/conv.py` | 2D correlation: direct loop (reference), sliding-window/im2col, FFT (linear and circular); `valid`/`full`/`same` modes; patch extraction |
| `lsi/model.py` | `LSIFilterBank`: one learned filter per class, read-out rules `center` / `max`, softmax cross-entropy, hand-derived gradients, `.npz` save/load |
| `lsi/train.py` | SGD + momentum, weight decay, cosine lr schedule, best-by-validation checkpointing |
| `scripts/train.py` | Training CLI |
| `scripts/gui.py` | Interactive pipeline viewer (Matplotlib + Tk) |
| `tests/` | Fast implementations checked against the nested-loop definition; linearity, shift-equivariance and circular-wraparound tests; data pipeline tests on synthetic IDX files; finite-difference gradient checks; read-out invariance tests |

## Status

- [x] Phase 0: setup
- [x] Phase 1: data
- [x] Phase 2: LSI core
- [x] Phase 3: model (filter bank, read-out rules, hand-derived gradients)
- [x] Phase 4: training
- [ ] Phases 5–9: experiments E1–E4 and write-up
