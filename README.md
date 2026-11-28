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
±5-decade reference set the KS test compares against — keep them.

## Number encoding

Numbers are encoded with **3 tokens**, `[sign, is_zero, log10|value|]`:
`sign` is 1 for positive and 0 for negative, `is_zero` is 1 only for exactly
zero (where the log is a placeholder 0.0), and `log10|value|` carries the
magnitude. A row is 13 columns: `[A(3), op one-hot(4), B(3), result(3)]`, so the
model input is 10 wide and the output head is 3 wide.

Everything — production, the sweep, the calculator and the metrics — uses this
one encoding through `run/tokenizer.py`. Do not introduce a second one; the
repo previously carried two and they drifted apart.

Decoding rounds both flags rather than scaling them: the sign and `is_zero`
heads are classifications, so a head at 0.6 reads as 1. Relative error is
computed in float64.
