import argparse
import csv
import json
import math
import os
import random
import time

import numpy
import torch
from torch import nn
from torch.utils.data import DataLoader

import dataset_gen
import helpers
import tokenizer
# The single-seed MLP used by train.py/calculator.py. run/model.py is the
# batched-seed architecture used by the sweep; the two are different modules,
# not two generations of the same one.
from calculator_model import CalculatorMLP

# Must be set before any parallel/interop work happens, so do it at import time.
# The interop pool defaults to the core count (12 here); leaving it high
# reintroduces the thread contention that makes this tiny model slower.
torch.set_num_interop_threads(1)

# ----------------------------------------------------------------------------
# Config. Every field here is written into the checkpoint so the calculator
# never has to guess how the model was built.
# ----------------------------------------------------------------------------
DATASET_SIZE = 10_000_000
TESTING_PERCENTAGE = 5  # 500k held-out rows, plenty for a stable within5
EPOCH_COUNT = 100  # see "Picking EPOCH_COUNT" below
LEARNING_RATE = 3e-3  # peak
BATCH_SIZE = 256  # was 64
HIDDEN_LAYERS = (64, 64, 64)
SEED = 42
ETA_MIN = 1e-5
WARMUP_STEPS = 500

# Number of columns in a freshly generated row.
INPUT_SIZE = 2 * tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS  # 8
OUTPUT_SIZE = tokenizer.TOKENS_PER_NUMBER  # 2
ROW_COLUMNS = INPUT_SIZE + OUTPUT_SIZE  # 10

# Everything the script reads or writes is anchored at the repo root so it
# behaves identically no matter which directory it is invoked from. Bulk data
# is regenerable and lives in data/ (untracked); checkpoints and logs are paid
# for and live in results/.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CHECKPOINT = os.path.join(RESULTS_DIR, "calculator_model.pt")
TRAIN_FILENAME = os.path.join(DATA_DIR, "training_data.csv")
TEST_FILENAME = os.path.join(DATA_DIR, "testing_data.csv")
LOG_FILENAME = os.path.join(RESULTS_DIR, "production_log.csv")
PLOT_FILENAME = os.path.join(RESULTS_DIR, "production_loss.png")


def set_threads(n_threads):
    """This model is tiny; extra threads make it *slower*, not faster.

    Measured on this laptop (32x32x32, bs64, interleaved rounds, best of 8):
        1 thread   ~900 steps/s
        2 threads  ~690 steps/s
        4 threads  ~590 steps/s
       12 threads   ~70 steps/s

    The tensors are too small for threading overhead to pay off, and past
    4 threads the cores contend badly. Default to 1.

    NOTE: set_num_threads() only controls the *intra-op* pool. PyTorch also
    keeps a separate *interop* pool (default = core count) that parallelises
    distinct ops; leaving it high reintroduces exactly the contention we are
    avoiding. Pin both. set_num_interop_threads() must run before any parallel
    work, hence it is called once at import.
    """
    torch.set_num_threads(n_threads)
    return n_threads


def csv_matches_current_format(path):
    """True if every row of `path` has the current column count.

    Lets a rerun regenerate just the CSVs left over from an older encoding
    instead of throwing away a split that is already correct.
    """
    try:
        with open(path, newline="") as f:
            for line in f:
                if line.strip():
                    return len(line.rstrip("\n").split(",")) == ROW_COLUMNS
        return False
    except OSError:
        return False


def build_data(force_regenerate=False):
    """Generate the 80/20 split once and reuse it on later runs."""
    training_size = int(DATASET_SIZE * (1 - TESTING_PERCENTAGE / 100))
    testing_size = int(DATASET_SIZE * TESTING_PERCENTAGE / 100)

    have_both = os.path.exists(TRAIN_FILENAME) and os.path.exists(TEST_FILENAME)
    if have_both and not force_regenerate:
        stale = [
            name
            for name in (TRAIN_FILENAME, TEST_FILENAME)
            if not csv_matches_current_format(name)
        ]
        if stale:
            print(
                f"[data] {', '.join(stale)} is in an old column format "
                f"(expected {ROW_COLUMNS} columns) — regenerating"
            )
        else:
            print(
                f"[data] reusing {TRAIN_FILENAME} / {TEST_FILENAME} "
                f"(pass --regenerate to rebuild)"
            )
            return training_size, testing_size

    print(f"[data] generating {training_size:,} train / {testing_size:,} test rows...")
    if force_regenerate or not os.path.exists(TEST_FILENAME):
        print(f"       {training_size:,} rows is the slow part (~15-25 min)")
    t0 = time.time()
    dataset_gen.create_dataset(TRAIN_FILENAME, training_size, progress=True)
    dataset_gen.create_dataset(TEST_FILENAME, testing_size, progress=True)
    print(f"[data] generated in {time.time() - t0:.1f}s")
    return training_size, testing_size


def compute_lr(
    step, total_steps, base_lr=LEARNING_RATE, warmup=WARMUP_STEPS, eta_min=ETA_MIN
):
    """Per-step schedule: linear warmup then cosine over the whole run.

    Kept as a standalone function so it can be unit-checked without training.
    """
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total_steps - warmup)
    return eta_min + 0.5 * (base_lr - eta_min) * (1 + math.cos(math.pi * p))


def train(model, loader, loss_function, stats, device, epochs=EPOCH_COUNT):
    """Per-STEP cosine with linear warmup.

    Data is standardized in the Dataset's __getitem__, so the loop only moves
    tensors. `stats` is accepted for signature compatibility and unused.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(loader) * epochs
    steps_per_epoch = len(loader)

    history = []
    global_step = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        epoch_losses = []
        t0 = time.time()

        for inputs, targets in loader:
            # Set the LR for THIS step before the update.
            lr = compute_lr(global_step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            inputs = inputs.to(device)
            targets = targets.to(device)
            loss = loss_function(model(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(inputs)
            epoch_losses.append(loss.item())
            global_step += 1

        average_loss = total_loss / len(loader.dataset)
        elapsed = time.time() - t0
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": average_loss,
                "lr_start_of_epoch": compute_lr(epoch * steps_per_epoch, total_steps),
                "lr_end_of_epoch": lr,
                "epoch_seconds": elapsed,
            }
        )

        # Progress line every epoch, as requested.
        print(
            f"epoch {epoch + 1:3d}/{epochs}  "
            f"train_loss {average_loss:.6f}  lr {lr:.7f}  "
            f"({elapsed:.1f}s)",
            flush=True,
        )

        if not numpy.isfinite(average_loss):
            raise ValueError(f"non-finite loss at epoch {epoch + 1} — stopped")

    return history


# ----------------------------------------------------------------------------
# Evaluation. The metric lives in evaluate.py so there is exactly one
# definition of within5; this module only adapts a Dataset into the batched
# tensors it wants, and --selftest checks the metric against a model-free
# oracle.
# ----------------------------------------------------------------------------


def iter_rows(dataset, batch_size=8192):
    """Yield (inputs, targets) tensor slices without a DataLoader."""
    for start in range(0, len(dataset), batch_size):
        stop = min(start + batch_size, len(dataset))
        index = torch.arange(start, stop)
        yield dataset.inputs[index], dataset.outputs[index]


def evaluate_split(model, dataset, stats, device, batch_size=8192):
    """Forward pass over a dataset. Returns (values, signs, logs, inputs, targets).

    Everything comes back in float64 so the metric arithmetic cannot be blamed
    on float32. Inputs/targets are the RAW (un-standardized) tokens.
    """
    model.eval()
    values, signs, logs = [], [], []
    with torch.no_grad():
        for inputs, targets in iter_rows(dataset, batch_size):
            standardized = helpers.standardize_inputs(inputs, stats).to(device)
            raw = model(standardized).cpu().double()
            log10_value = torch.clamp(
                raw[:, 1] * stats["sigma_out"] + stats["mu_out"],
                helpers.LOG10_MIN,
                helpers.LOG_CLIP,
            )
            sign = torch.where(raw[:, 0].round() == 1, 1.0, -1.0)
            value = sign * torch.pow(10.0, log10_value)
            signs.append(sign)
            logs.append(log10_value)
            # Zero is not a class any more: a log at the floor IS the model
            # predicting zero, so it decodes to exactly zero and no separate
            # flag decides it.
            values.append(
                torch.where(
                    log10_value <= helpers.LOG10_MIN, torch.zeros_like(value), value
                )
            )

    inputs = dataset.inputs.double()
    targets = dataset.outputs.double()
    return (
        torch.cat(values),
        torch.cat(signs),
        torch.cat(logs),
        inputs,
        targets,
    )


def _exact_results(inputs):
    """Exact answers for the decoded inputs, in float64. Fully vectorized."""
    num_block = tokenizer.TOKENS_PER_NUMBER
    op_block = tokenizer.NUM_OPERATORS

    def number(block):
        sign = torch.where(block[:, 0].round() == 1, 1.0, -1.0)
        magnitude = torch.pow(10.0, block[:, 1])
        value = sign * magnitude
        return torch.where(
            block[:, 1] <= helpers.LOG10_MIN, torch.zeros_like(value), value
        )

    a = number(inputs[:, :num_block])
    b = number(inputs[:, num_block + op_block : num_block + op_block + num_block])
    op_index = torch.argmax(inputs[:, num_block : num_block + op_block], dim=1)

    result = torch.empty_like(a)
    for index, function in enumerate(tokenizer.OPERATORS):
        mask = op_index == index
        if mask.any():
            result[mask] = function(a[mask], b[mask])
    return result


def compute_metrics(inputs, target_tokens, values, signs, logs, tolerance=5e-2):
    """within5 and friends, in float64, on the 2-token encoding.

    Definition: relative error |pred - true| / |true| against truth
    recomputed in float64 from the DECODED (float32-rounded) inputs. Rows whose
    true result is exactly zero are dropped, because a relative error against
    zero has no denominator; nothing is dropped in practice, since the
    generator rejects zero results and they cannot be encoded.
    """
    exact = _exact_results(inputs)
    nonzero = exact != 0
    safe_exact = torch.where(nonzero, torch.abs(exact), torch.ones_like(exact))

    relative = torch.abs(values - exact) / safe_exact
    relative = relative[nonzero]

    target_values = _decode_targets(target_tokens)
    quantization = (torch.abs(target_values - exact) / safe_exact)[nonzero]
    target_signs = torch.where(target_tokens[:, 0].round() == 1, 1.0, -1.0)

    count = max(int(relative.numel()), 1)
    metrics = {
        "n": int(relative.numel()),
        "within5": float((relative < tolerance).double().sum()) / count,
        "within1": float((relative < 1e-2).double().sum()) / count,
        "mean": float(relative.mean()) if relative.numel() else 0.0,
        "median": float(relative.median()) if relative.numel() else 0.0,
        "p90": float(torch.quantile(relative, 0.90)) if relative.numel() else 0.0,
        "p99": float(torch.quantile(relative, 0.99)) if relative.numel() else 0.0,
        "quantization_max": float(quantization.max()) if quantization.numel() else 0.0,
        # No reference row has a zero result: dataset_gen rejects |r| <= 1e-18,
        # and a zero could not be encoded anyway.
        "zeros_target": 0,
        # The model can still say "zero" by driving its log head to the floor.
        # That is a guaranteed miss: zero is not in the domain, so it counts
        # against the score like any other wrong magnitude.
        "zero_hits": int((logs[nonzero] <= helpers.LOG10_MIN).sum()),
        "sign_accuracy": float(
            (signs[nonzero].round() == target_signs[nonzero]).double().mean()
        )
        if int(nonzero.sum())
        else 0.0,
    }

    op_index = torch.argmax(
        inputs[
            :,
            tokenizer.TOKENS_PER_NUMBER : tokenizer.TOKENS_PER_NUMBER
            + tokenizer.NUM_OPERATORS,
        ],
        dim=1,
    )
    nonzero_op = op_index[nonzero]
    for index, symbol in enumerate(tokenizer.OPERATOR_SYMBOLS):
        per_op = relative[nonzero_op == index]
        metrics[f"op_{symbol}"] = (
            float((per_op < tolerance).double().mean()) if per_op.numel() else 0.0
        )

    coefficients = _regress_coefficients(inputs, logs, nonzero)
    for symbol in tokenizer.OPERATOR_SYMBOLS:
        (
            metrics[f"coef_{symbol}_int"],
            metrics[f"coef_{symbol}_a"],
            metrics[f"coef_{symbol}_b"],
        ) = coefficients[symbol]
    return metrics


def _decode_targets(targets):
    """[sign, log10|value|] token rows -> float64 physical values."""
    sign = torch.where(targets[:, 0].round() == 1, 1.0, -1.0)
    value = sign * torch.pow(10.0, targets[:, 1])
    return torch.where(
        targets[:, 1] <= helpers.LOG10_MIN, torch.zeros_like(value), value
    )


def _regress_coefficients(inputs, logs, nonzero):
    """log_pred ~ intercept + a*log|A| + b*log|B|, one fit per operator."""
    num_block = tokenizer.TOKENS_PER_NUMBER
    op_block = tokenizer.NUM_OPERATORS
    log_a = inputs[:, 1]
    log_b = inputs[:, num_block + op_block + 1]
    op_index = torch.argmax(inputs[:, num_block : num_block + op_block], dim=1)

    out = {}
    for index, symbol in enumerate(tokenizer.OPERATOR_SYMBOLS):
        mask = (op_index == index) & nonzero
        if int(mask.sum()) < 10:
            out[symbol] = (float("nan"), float("nan"), float("nan"))
            continue
        design = torch.stack(
            [
                torch.ones(int(mask.sum()), dtype=torch.float64),
                log_a[mask],
                log_b[mask],
            ],
            dim=1,
        )
        solution = torch.linalg.lstsq(design, logs[mask].unsqueeze(1)).solution
        out[symbol] = tuple(float(v) for v in solution.flatten())
    return out


def print_metrics(metrics, label="test"):
    print(f"\n=== {label} metrics (n={metrics['n']}) ===")
    print(f"  within5          {metrics['within5']:6.1%}")
    print(f"  within1          {metrics['within1']:6.1%}")
    print(f"  mean             {metrics['mean']:7.4f}")
    print(f"  median           {metrics['median']:7.4f}")
    print(f"  p90              {metrics['p90']:7.4f}")
    print(f"  p99              {metrics['p99']:7.4f}")
    print(f"  quantization_max {metrics['quantization_max']:7.4f}")
    print(f"  sign_accuracy    {metrics['sign_accuracy']:6.2%}")
    print(f"  predicted exactly zero: {metrics['zero_hits']}")
    print("  per operator (within5):")
    for symbol in tokenizer.OPERATOR_SYMBOLS:
        print(f"    {symbol}  {metrics.get(f'op_{symbol}', 0):6.1%}")
    print("  coefficients (target for + and *: a,b near +1;  for - and /: a~+1, b~-1):")
    for symbol in tokenizer.OPERATOR_SYMBOLS:
        print(
            f"    {symbol}  int={metrics[f'coef_{symbol}_int']:+.4f}  "
            f"a={metrics[f'coef_{symbol}_a']:+.4f}  "
            f"b={metrics[f'coef_{symbol}_b']:+.4f}"
        )


def evaluate_and_report(model, test_dataset, stats, device):
    """Run the metric on the held-out split. This is the number to quote."""
    values, signs, logs, inputs, targets = evaluate_split(
        model, test_dataset, stats, device
    )
    metrics = compute_metrics(inputs, targets, values, signs, logs)
    print_metrics(metrics, label="test")
    return metrics


# ----------------------------------------------------------------------------
# Self-test: everything that can be checked without training a model.
# ----------------------------------------------------------------------------


def selftest():
    """Model-free checks. Exits non-zero on failure. Costs seconds, not GPU time."""
    failures = []

    def check(name, condition, detail=""):
        status = "ok  " if condition else "FAIL"
        print(f"  [{status}] {name}{(' — ' + detail) if detail else ''}")
        if not condition:
            failures.append(name)

    print("tokenizer")
    check(
        "zero tokenises to [sign 1, log -inf]",
        tokenizer.tokenize_num(0.0)[0] == 1
        and numpy.isneginf(tokenizer.tokenize_num(0.0)[1]),
        f"got {tokenizer.tokenize_num(0.0)}",
    )
    check(
        "zero is not representable",
        tokenizer.detokenize_num([1, float("-inf")]) == 0.0,
    )
    check(
        "below the log floor decodes to zero",
        tokenizer.detokenize_num([0, tokenizer.LOG10_MIN - 1.0]) == 0.0,
    )
    check("positive sign is 1", tokenizer.tokenize_num(5678)[0] == 1)
    check("negative sign is 0", tokenizer.tokenize_num(-5678)[0] == 0)
    check("TOKENS_PER_NUMBER is 2", tokenizer.TOKENS_PER_NUMBER == 2)
    for value in (1.0, -1.0, 1e-5, -3.7e4, 1e18):
        roundtrip = tokenizer.detokenize_num(tokenizer.tokenize_num(value))
        check(f"round trip {value:g}", numpy.isclose(roundtrip, value, rtol=1e-6))

    print("sizes")
    check("input size 8", INPUT_SIZE == 8, f"got {INPUT_SIZE}")
    check("output size 2", OUTPUT_SIZE == 2, f"got {OUTPUT_SIZE}")
    check("row has 10 columns", ROW_COLUMNS == 10, f"got {ROW_COLUMNS}")

    print("generated rows")
    sample_path = os.path.join(DATA_DIR, "_selftest_rows.csv")
    dataset_gen.create_dataset(sample_path, 2000)
    raw, columns = helpers.load_csv(sample_path)
    check("row has 10 columns", columns == ROW_COLUMNS, f"got {columns}")
    check("no zero results in sample", bool((raw[:, 9] > tokenizer.LOG10_MIN).all()))
    check(
        "every log neuron is finite",
        bool(numpy.isfinite(raw).all()),
    )
    check(
        "operator one-hot intact",
        bool(set(numpy.argmax(raw[:, 2:6], axis=1)) <= {0, 1, 2, 3}),
    )
    os.remove(sample_path)

    print("reference CSVs load in the 2-token layout")
    legacy = os.path.join(DATA_DIR, "test_fixed.csv")
    if os.path.exists(legacy):
        legacy_raw, legacy_columns = helpers.load_csv(legacy)
        check("reference rows are 10 columns", legacy_columns == ROW_COLUMNS)
        check(
            "reference signs are 0/1",
            bool(set(numpy.unique(legacy_raw[:, [0, 5, 8]])) <= {0.0, 1.0}),
        )
        check(
            "reference logs are finite (no zero rows)",
            bool(numpy.isfinite(legacy_raw).all()),
        )
    else:
        print(f"  [skip] {legacy} not present")

    print("stats over rows that are all finite")
    tiny = numpy.array(
        [
            [1, 2.0, 1, 0, 0, 0, 1, 2.0, 1, 3.0],
            [1, 4.0, 0, 1, 0, 0, 1, 2.0, 1, 3.0],
        ],
        dtype="float32",
    )
    tiny_path = os.path.join(DATA_DIR, "_selftest_stats.csv")
    numpy.savetxt(tiny_path, tiny, delimiter=",", fmt="%g")
    stats = helpers.compute_stats(tiny_path, INPUT_SIZE, OUTPUT_SIZE)
    os.remove(tiny_path)
    check(
        "mu_in is the mean of all four operand logs",
        numpy.isclose(stats["mu_in"], 2.5, atol=1e-6),
        f"got {stats['mu_in']}",
    )

    print("metric oracle (a perfect model must score within5 = 1.0)")
    rows = 20_000
    inputs, targets = _oracle_rows(rows)
    values = _decode_targets(targets)
    signs = torch.where(targets[:, 0].round() == 1, 1.0, -1.0)
    logs = targets[:, 1].double()
    metrics = compute_metrics(inputs, targets, values, signs, logs)
    check(
        "oracle within5 == 1.0",
        abs(metrics["within5"] - 1.0) < 1e-9,
        f"got {metrics['within5']:.6f}",
    )
    check("oracle within1 == 1.0", abs(metrics["within1"] - 1.0) < 1e-9)
    check(
        "oracle median error is quantization only",
        metrics["median"] < 1e-3,
        f"{metrics['median']:.2e}",
    )
    check("oracle predicts no zeros", metrics["zero_hits"] == 0)

    print("metric catches a wrong answer")
    shifted = targets.clone()
    shifted[:, 1] = shifted[:, 1] + 0.05  # ~12% error on every row
    wrong = compute_metrics(
        inputs,
        targets,
        _decode_targets(shifted),
        torch.where(shifted[:, 0].round() == 1, 1.0, -1.0),
        shifted[:, 1].double(),
    )
    check(
        "within5 drops when predictions are off by 12%",
        wrong["within5"] < 0.05,
        f"got {wrong['within5']:.3f}",
    )
    zeroed = targets.clone()
    zeroed[:, 1] = helpers.LOG10_MIN  # the model saying "zero" on every row
    zero_metrics = compute_metrics(
        inputs,
        targets,
        _decode_targets(zeroed),
        torch.where(zeroed[:, 0].round() == 1, 1.0, -1.0),
        zeroed[:, 1].double(),
    )
    check(
        "predicting zero on every row scores within5 == 0",
        zero_metrics["within5"] == 0.0 and zero_metrics["zero_hits"] == rows,
        f"within5={zero_metrics['within5']:.3f} zero_hits={zero_metrics['zero_hits']}",
    )

    print("decode rounds the sign and floors the log")
    check(
        "tokens_from_vector rounds sign 0.6 to 1",
        helpers.tokens_from_vector([0.6, 3.0])[0] == 1.0,
    )
    check(
        "tokens_from_vector rounds sign 0.4 to 0",
        helpers.tokens_from_vector([0.4, 3.0])[0] == 0.0,
    )
    check(
        "decode_number floors the log at LOG10_MIN",
        helpers.tokens_from_vector([1.0, -100.0])[1] == helpers.LOG10_MIN,
    )
    check(
        "decode_number matches a manual decode",
        numpy.isclose(helpers.decode_number([0.0, 2.0]), -100.0, rtol=1e-12),
        f"got {helpers.decode_number([0.0, 2.0])}",
    )

    print("LR schedule")
    check("warmup starts near zero", compute_lr(0, 1000) < LEARNING_RATE * 0.01)
    check(
        "warmup ends at base",
        numpy.isclose(compute_lr(WARMUP_STEPS - 1, 100000), LEARNING_RATE, rtol=1e-6),
    )
    check(
        "ends at eta_min", numpy.isclose(compute_lr(100000, 100000), ETA_MIN, rtol=1e-6)
    )
    check("mid-run is between", ETA_MIN < compute_lr(50000, 100000) < LEARNING_RATE)

    print("CSV column count is checked")
    if os.path.exists(legacy):
        check(
            "csv_matches_current_format(test_fixed.csv) is True",
            csv_matches_current_format(legacy),
        )

    print()
    if failures:
        print(f"SELFTEST FAILED: {len(failures)} check(s): {failures}")
        raise SystemExit(1)
    print(f"SELFTEST PASSED: all checks green, no training run needed")


def _oracle_rows(count):
    """Generate `count` rows in memory, using the same sampler as the CSVs."""
    import csv as csv_module
    import io

    buffer = io.StringIO()
    writer = csv_module.writer(buffer)
    for _ in range(count):
        writer.writerow(dataset_gen.create_entry())
    buffer.seek(0)
    raw = numpy.loadtxt(buffer, delimiter=",", dtype="float64")
    inputs = torch.from_numpy(raw[:, :INPUT_SIZE])
    targets = torch.from_numpy(raw[:, INPUT_SIZE : INPUT_SIZE + OUTPUT_SIZE])
    return inputs, targets


# ----------------------------------------------------------------------------
# Saving and reporting
# ----------------------------------------------------------------------------


def save_checkpoint(model, stats, metrics, history, args, total_steps):
    """Save weights + config + standardization stats in one file.

    stats MUST travel with the weights: the calculator has to standardize its
    input the same way, and un-standardize the output the same way. Without
    them the saved weights are useless.
    """
    payload = {
        "format_version": 4,  # 4 = [sign, log10], 2 tokens per number, no zero
        "state_dict": model.state_dict(),
        "stats": stats,
        "config": {
            "hidden_layers": list(HIDDEN_LAYERS),
            "input_size": INPUT_SIZE,
            "output_size": OUTPUT_SIZE,
            "tokens_per_number": tokenizer.TOKENS_PER_NUMBER,
            "log10_min": tokenizer.LOG10_MIN,
            "dataset_size": DATASET_SIZE,
            "testing_percentage": TESTING_PERCENTAGE,
            "epochs": args.epochs,
            "batch_size": BATCH_SIZE,
            "lr": LEARNING_RATE,
            "eta_min": ETA_MIN,
            "warmup_steps": WARMUP_STEPS,
            "total_steps": total_steps,
            "scheduler": "cosine_per_step_with_warmup",
            "seed": SEED,
            "max_exponent": dataset_gen.MAX_EXPONENT,
            "device": str(args.device),
            "threads": args.threads,
        },
        "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        "history": history,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(payload, CHECKPOINT)
    print(f"[save] wrote {CHECKPOINT} ({os.path.getsize(CHECKPOINT) / 1024:.0f} KB)")
    with open(CHECKPOINT.replace(".pt", "_config.json"), "w") as f:
        json.dump({k: v for k, v in payload.items() if k != "state_dict"}, f, indent=2)


def write_log(history):
    with open(LOG_FILENAME, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "lr_start_of_epoch",
                "lr_end_of_epoch",
                "epoch_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(history)
    print(f"[log] wrote {LOG_FILENAME}")


def plot_loss(history):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # plotting is a nicety, never fatal
        print(f"[plot] skipped ({exc})")
        return

    epochs = [h["epoch"] for h in history]
    losses = [h["train_loss"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs, losses, marker="o", ms=3)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("MSE loss (standardized)")
    ax[0].set_title("train loss per epoch")
    ax[0].grid(alpha=0.3)

    ax[1].plot(epochs, losses, marker="o", ms=3)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("MSE loss (log scale)")
    ax[1].set_title("train loss, log scale")
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_FILENAME, dpi=140)
    plt.close(fig)
    print(f"[plot] wrote {PLOT_FILENAME}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="BLAS threads; 1 is fastest for this model (default 1)",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="rebuild the CSVs instead of reusing existing ones",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCH_COUNT, help="override epoch count"
    )
    parser.add_argument(
        "--loader-workers",
        type=int,
        default=0,
        help="DataLoader workers (0 = load in-process; the CSVs already exist)",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="run the model-free checks and exit (no training)",
    )
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")

    set_threads(args.threads)
    torch.manual_seed(SEED)
    numpy.random.seed(SEED)
    random.seed(SEED)

    print(
        f"[cfg] {'x'.join(map(str, HIDDEN_LAYERS))} "
        f"({tokenizer.TOKENS_PER_NUMBER} tokens/number)  "
        f"dataset={DATASET_SIZE:,}  epochs={args.epochs}  "
        f"batch={BATCH_SIZE}  lr={LEARNING_RATE}  device={args.device}  "
        f"threads={args.threads}"
    )

    build_data(force_regenerate=args.regenerate)

    stats = helpers.compute_stats(TRAIN_FILENAME, INPUT_SIZE, OUTPUT_SIZE)
    print(f"[stats] {stats}")

    # Standardization happens inside the Dataset, so DataLoader workers share
    # the work instead of stalling the training thread.
    training_dataset = helpers.ArithmeticDataset(
        TRAIN_FILENAME, INPUT_SIZE, OUTPUT_SIZE, stats=stats
    )
    testing_dataset = helpers.ArithmeticDataset(
        TEST_FILENAME, INPUT_SIZE, OUTPUT_SIZE, stats=stats
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)
    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=args.loader_workers,
    )
    testing_loader = DataLoader(testing_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = CalculatorMLP(INPUT_SIZE, OUTPUT_SIZE, HIDDEN_LAYERS).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    loss_function = nn.MSELoss()
    total_steps = len(training_loader) * args.epochs
    print(
        f"[model] {n_params:,} parameters, {len(training_loader)} steps/epoch, "
        f"{total_steps:,} total steps"
    )
    print(
        f"[sched] {WARMUP_STEPS}-step linear warmup, then cosine per step "
        f"{LEARNING_RATE} -> {ETA_MIN} over {total_steps:,} steps"
    )

    t0 = time.time()
    history = train(
        model, training_loader, loss_function, stats, args.device, epochs=args.epochs
    )
    total = time.time() - t0
    print(f"[train] finished in {total / 60:.1f} min")

    metrics = evaluate_and_report(model, testing_dataset, stats, args.device)

    write_log(history)
    plot_loss(history)
    save_checkpoint(model, stats, metrics, history, args, total_steps)

    print("\nModel saved. Now run:  python calculator.py")


if __name__ == "__main__":
    main()
