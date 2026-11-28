# Epic Calculator

A small PyTorch MLP that *approximates* arithmetic (`+ − × ÷`) on pairs of real
numbers. Given `(a, op, b)` it predicts the result; operands are sampled
log-uniformly, so results can be far larger or smaller than the inputs.

```
run/      executable code (flat — modules import each other by bare name)
tests/    tests — offline, CPU-only
results/  summaries and analysis (paid for; regenerate detail by re-running)
data/     bulk CSVs and caches (untracked, regenerable, delete freely)
```

## Use

```bash
pip install torch numpy pandas scipy matplotlib

python run/train.py [--device cuda] [--selftest]  # train -> results/
python run/calculator.py "5 * 78"                 # run the model
python run/calculator.py --demo
python run/calculator.py --test                   # accuracy on the held-out set
python run/sweep.py --help                        # hyperparameter sweep
python tests/run_tests.py                         # all tests
```

All paths are anchored at the repo root, so commands work from any directory.
`data/train_fixed.csv` (160k rows) and `test_fixed.csv` (20k rows) are the frozen
±5-decade reference set the KS test compares against — keep them. They were
migrated from 13 to 10 columns by dropping the three `is_zero` columns, which
were 0 on every row: the surviving values are unchanged.

## Number encoding

Numbers are encoded with **2 tokens**, `[sign, log10|value|]`: `sign` is 1 for
positive and 0 for negative, and `log10|value|` carries the magnitude. A row is
10 columns: `[A(2), op one-hot(4), B(2), result(2)]`, so the model input is 8
wide and the output head is 2 wide.

**Zero is not representable.** `log10(0)` is undefined, so there is no token
for it: `tokenize_num(0)` yields `[1, -inf]`, and a log at or below
`tokenizer.LOG10_MIN` decodes back to exactly zero. Everything that would
produce a zero refuses instead — `dataset_gen` redraws rows whose result is not
strictly inside `1e-18 < |result| < 1e18`, the samplers raise rather than
encode one, and `calculator.py` rejects a zero operand, a divisor of zero, and
an exact result of zero. A model output at the bottom of the log range decodes
to zero and is scored as a miss, not as a class.

Everything — production, the sweep, the calculator and the metrics — uses this
one encoding through `run/tokenizer.py`. Do not introduce a second one; the
repo previously carried two and they drifted apart.

Decoding rounds the sign rather than scaling it: the sign is a classification,
so a head at 0.6 reads as 1. Relative error is computed in float64.
