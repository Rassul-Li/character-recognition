# character-recognition

Recognizing handwritten digits with a strictly linear shift-invariant (LSI) system: a bank of
learned 2D filters (the "conv layer" of a CNN, with nothing else) followed by an argmax decision.
Built with NumPy and Matplotlib only.

## Getting started

```bash
pip install -r requirements.txt
python -m lsi.data                          # downloads MNIST into data/ and prints a summary
python -m unittest discover -s tests -t .   # or: pytest
```

## Layout

| Path | Contents |
|------|----------|
| `lsi/data.py` | MNIST download + IDX parsing, normalization, centering on a zero-padded canvas, train/val/test split, integer `shift` |
| `lsi/conv.py` | 2D correlation: direct loop (reference), sliding-window/im2col, FFT (linear and circular); `valid`/`full`/`same` modes; patch extraction |
| `tests/` | Fast implementations checked against the nested-loop definition; linearity, shift-equivariance and circular-wraparound tests; data pipeline tests on synthetic IDX files |

## Status

- [x] Phase 0: setup
- [x] Phase 1: data
- [x] Phase 2: LSI core
- [ ] Phase 3: model (filter bank, read-out rules, hand-derived gradients)
- [ ] Phase 4: training
- [ ] Phases 5–9: experiments E1–E4 and write-up
