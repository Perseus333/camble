"""Calculator and evaluation path, in the repo's one (3-token) encoding.

These are the regressions that made `calculator.py --test` unusable:

  test_single_tokenizer   — run/tokenizer.py is the only number encoding, it is
                            3 tokens per number, and no version-suffixed
                            duplicate module has crept back in.
  test_calculator_metrics — a model that reproduces the reference targets
                            exactly must score within5 = 1.0 and a
                            quantization_max at the float32 noise floor. This
                            fails if the metric is fed standardized inputs or
                            standardized targets.
  test_calculator_cli     — the `--test` and one-shot paths run end to end on a
                            real checkpoint, so a missing/broken module import
                            (which once made `--test` unusable) fails the test.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(REPO_ROOT, "run")
DATA_DIR = os.path.join(REPO_ROOT, "data")
REF_TEST_CSV = os.path.join(DATA_DIR, "test_fixed.csv")

if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

import helpers
import tokenizer
import evaluate
from calculator_model import CalculatorMLP

INPUT_SIZE = 2 * tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS
OUTPUT_SIZE = tokenizer.TOKENS_PER_NUMBER


def test_single_tokenizer():
    assert tokenizer.TOKENS_PER_NUMBER == 3, tokenizer.TOKENS_PER_NUMBER
    # Exactly one encoding means exactly one tokenizer module. A version-suffixed
    # duplicate is how the two drifted apart before.
    duplicates = [f for f in os.listdir(RUN_DIR) if f.startswith(("v1_", "v2_"))]
    assert duplicates == [], f"version-suffixed modules are back: {duplicates}"
    for name in os.listdir(RUN_DIR):
        if not name.endswith(".py"):
            continue
        source = open(os.path.join(RUN_DIR, name)).read()
        assert "v2_tokenizer" not in source, f"{name} still imports v2_tokenizer"

    assert tokenizer.tokenize_num(0) == [1, 1, 0.0]
    assert tokenizer.tokenize_num(5678) == [1, 0, np.log10(5678)]
    assert tokenizer.tokenize_num(-5678)[0] == 0
    assert tokenizer.detokenize_num([1, 0, 2.0]) == 100.0
    assert tokenizer.detokenize_num([0, 0, 2.0]) == -100.0
    assert tokenizer.detokenize_num([0, 1, 5.0]) == 0
    # The reference CSV and the tokenizer agree on the sign convention.
    raw = np.loadtxt(REF_TEST_CSV, delimiter=",", dtype="float64", max_rows=200)
    assert set(np.unique(raw[:, [0, 7, 10]])) <= {0.0, 1.0}
    assert (raw[:, [1, 8, 11]] == 0).all(), "reference data marks a zero operand"
    print("[test_single_tokenizer] OK")


class _PerfectModel(torch.nn.Module):
    """Emits the reference targets, standardized, in loader order."""

    def __init__(self, targets, stats):
        super().__init__()
        self.register_buffer("sign", targets[:, 0])
        self.register_buffer("zero", targets[:, 1])
        self.register_buffer(
            "std_log", (targets[:, 2] - stats["mu_out"]) / stats["sigma_out"]
        )
        self.i = 0

    def forward(self, inputs):
        n = inputs.size(0)
        out = torch.stack(
            [
                self.sign[self.i : self.i + n],
                self.zero[self.i : self.i + n],
                self.std_log[self.i : self.i + n],
            ],
            dim=1,
        )
        self.i += n
        return out


def test_calculator_metrics():
    """The metric must score a perfect model exactly, on raw tokens."""
    from torch.utils.data import DataLoader

    raw = np.loadtxt(REF_TEST_CSV, delimiter=",", dtype="float64")
    targets = torch.from_numpy(raw[:, INPUT_SIZE : INPUT_SIZE + OUTPUT_SIZE])
    stats = {"mu_in": -0.09, "sigma_in": 2.87, "mu_out": 0.68, "sigma_out": 3.51}

    # stats=None is what the calculator uses: the metric needs raw inputs.
    dataset = helpers.ArithmeticDataset(
        REF_TEST_CSV, INPUT_SIZE, OUTPUT_SIZE, stats=None
    )
    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    model = _PerfectModel(targets.float(), stats)
    predictions, got_targets = evaluate.evaluate(model, loader, "cpu", stats)
    metrics = evaluate.compute_metrics(dataset, predictions, got_targets)

    assert metrics["n"] == len(raw), metrics["n"]
    assert abs(metrics["within5"] - 1.0) < 1e-9, metrics["within5"]
    assert metrics["quantization_max"] < 1e-2, (
        f"quantization_max {metrics['quantization_max']:.3e} — the metric is "
        f"being fed standardized inputs or targets"
    )
    assert abs(metrics["sign_accuracy"] - 1.0) < 1e-9, metrics["sign_accuracy"]

    # And the same quantization figure computed straight from the CSV, using
    # the SAME float32 tokens the metric reads. Comparing against float64
    # inputs would be wrong: a handful of near-cancellation rows differ in the
    # 4th digit purely from float32 rounding of the operands, and the metric is
    # correct to use what the model actually saw.
    decode = lambda s, z, l: np.where(  # noqa: E731
        np.round(z) == 1, 0.0, np.where(np.round(s) == 1, 1.0, -1.0) * 10.0**l
    )
    raw32 = raw.astype("float32").astype("float64")
    a = decode(raw32[:, 0], raw32[:, 1], raw32[:, 2])
    b = decode(raw32[:, 7], raw32[:, 8], raw32[:, 9])
    exact = np.abs(a) * 0.0
    op = raw32[:, 3:7].argmax(axis=1)
    for index, function in enumerate(
        (lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y, lambda x, y: x / y)
    ):
        mask = op == index
        exact[mask] = function(a[mask], b[mask])
    stored = decode(raw32[:, 10], raw32[:, 11], raw32[:, 12])
    independent = np.abs(np.abs(stored - exact) / exact).max()
    assert abs(independent - metrics["quantization_max"]) < 1e-6, (
        f"metric {metrics['quantization_max']:.3e} vs CSV {independent:.3e}"
    )
    # From full-precision inputs the same quantity is far smaller, which pins
    # the figure to float32 operand rounding rather than a decode mistake.
    exact64 = np.abs(a) * 0.0
    a64 = decode(raw[:, 0], raw[:, 1], raw[:, 2])
    b64 = decode(raw[:, 7], raw[:, 8], raw[:, 9])
    for index, function in enumerate(
        (lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y, lambda x, y: x / y)
    ):
        mask = op == index
        exact64[mask] = function(a64[mask], b64[mask])
    stored64 = decode(raw[:, 10], raw[:, 11], raw[:, 12])
    assert np.abs(np.abs(stored64 - exact64) / exact64).max() < 1e-12
    print(
        f"[test_calculator_metrics] OK (within5=1.0, "
        f"quant_max={metrics['quantization_max']:.3e})"
    )


def _make_checkpoint(path):
    model = CalculatorMLP(INPUT_SIZE, OUTPUT_SIZE, (16, 16))
    torch.save(
        {
            "format_version": 3,
            "state_dict": model.state_dict(),
            "stats": {"mu_in": 0.0, "sigma_in": 1.0, "mu_out": 0.0, "sigma_out": 1.0},
            "config": {
                "input_size": INPUT_SIZE,
                "output_size": OUTPUT_SIZE,
                "hidden_layers": [16, 16],
                "dataset_size": 0,
            },
            "metrics": {},
            "saved_at": "test",
        },
        path,
    )


def test_calculator_cli():
    """One-shot and --test must both run against a real 3-token checkpoint."""
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = os.path.join(tmp, "calculator_model.pt")
        _make_checkpoint(checkpoint)

        one_shot = subprocess.run(
            [sys.executable, os.path.join(RUN_DIR, "calculator.py"),
             "--checkpoint", checkpoint, "5 * 78"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
        )
        assert one_shot.returncode == 0, one_shot.stderr[-2000:]
        assert "model says" in one_shot.stdout, one_shot.stdout

        full = subprocess.run(
            [sys.executable, os.path.join(RUN_DIR, "calculator.py"),
             "--checkpoint", checkpoint, "--test"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
        )
        assert full.returncode == 0, full.stderr[-2000:]
        assert "test metrics" in full.stdout, full.stdout
        assert "ModuleNotFoundError" not in full.stderr, full.stderr
        # The quantization figure must be physical, not a standardized-log blowup.
        line = [l for l in full.stdout.splitlines() if "quantization_max" in l][0]
        assert float(line.split()[-1]) < 1.0, line
    print("[test_calculator_cli] OK")


if __name__ == "__main__":
    test_single_tokenizer()
    test_calculator_metrics()
    test_calculator_cli()
    print("[test_calculator] all OK")
