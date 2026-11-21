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

## Layout

| Path | Contents |
|------|----------|
| `lsi/data.py` | MNIST download + IDX parsing, normalization, centering on a zero-padded canvas, train/val/test split, integer `shift` |
| `lsi/conv.py` | 2D correlation: direct loop (reference), sliding-window/im2col, FFT (linear and circular); `valid`/`full`/`same` modes; patch extraction |
| `lsi/model.py` | `LSIFilterBank`: one learned filter per class, read-out rules `center` / `max`, softmax cross-entropy, hand-derived gradients, `.npz` save/load |
| `tests/` | Fast implementations checked against the nested-loop definition; linearity, shift-equivariance and circular-wraparound tests; data pipeline tests on synthetic IDX files; finite-difference gradient checks; read-out invariance tests |

## Status

- [x] Phase 0: setup
- [x] Phase 1: data
- [x] Phase 2: LSI core
- [x] Phase 3: model (filter bank, read-out rules, hand-derived gradients)
- [ ] Phase 4: training
- [ ] Phases 5–9: experiments E1–E4 and write-up
