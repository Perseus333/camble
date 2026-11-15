"""Sweep harness: run a batch of configs overnight, log to CSV, resume on crash.

Usage:
    python harness.py

- Generates train_fixed.csv / test_fixed.csv once and reuses them.
- Appends one row per finished run to sweep_results.csv.
- Resumable: re-running skips configs already in sweep_done.jsonl.
- Failures logged to failures.log; harness continues with the next config.
"""

import hashlib
import json
import math
import os
import random
import time
import traceback

import numpy
import pandas
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

import dataset_gen
import helpers
import tokenizer
from evaluate import compute_metrics, evaluate
from model import ArithmeticDataset, CalculatorMLP, compute_stats

DEVICE = "cpu"
TRAIN_CSV = "train_fixed.csv"
TEST_CSV = "test_fixed.csv"
RESULTS_CSV = "sweep_results.csv"
DONE_LOG = "sweep_done.jsonl"
FAILURES_LOG = "failures.log"

INPUT_SIZE = 2 * tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS  # 10
OUTPUT_SIZE = tokenizer.TOKENS_PER_NUMBER  # 3
MAX_DATASET = 160_000
TEST_SIZE = 20_000
TRAIN_EVAL_SUBSAMPLE = 20_000


# --------------------------------------------------------------------------
# Fixed data
# --------------------------------------------------------------------------


def ensure_fixed_data():
    if os.path.exists(TRAIN_CSV) and os.path.exists(TEST_CSV):
        return
    print(
        f"generating {TRAIN_CSV} ({MAX_DATASET} rows) and {TEST_CSV} ({TEST_SIZE} rows)"
    )
    random.seed(0)
    dataset_gen.create_dataset(TRAIN_CSV, MAX_DATASET)
    random.seed(1)
    dataset_gen.create_dataset(TEST_CSV, TEST_SIZE)


_FULL_TRAIN = None


def load_full_train():
    global _FULL_TRAIN
    if _FULL_TRAIN is None:
        _FULL_TRAIN = pandas.read_csv(TRAIN_CSV, header=None).values.astype("float32")
    return _FULL_TRAIN


# --------------------------------------------------------------------------
# Config handling
# --------------------------------------------------------------------------


def config_hash(cfg):
    c = dict(cfg)
    c["hidden_layers"] = list(c["hidden_layers"])
    return hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def layers_str(hidden_layers):
    return "x".join(str(x) for x in hidden_layers)


def load_done():
    if not os.path.exists(DONE_LOG):
        return set()
    done = set()
    with open(DONE_LOG) as f:
        for line in f:
            try:
                done.add(json.loads(line)["hash"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def append_result(row):
    df = pandas.DataFrame([row])
    df.to_csv(
        RESULTS_CSV, mode="a", header=not os.path.exists(RESULTS_CSV), index=False
    )


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------


def train_model(model, train_ds, cfg, stats):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=1e-5
    )
    loss_function = nn.MSELoss()

    generator = torch.Generator()
    generator.manual_seed(cfg["seed"])
    loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=generator
    )

    loss_at = {f"loss_e{e}": float("nan") for e in (1, 5, 10, 25, 50)}
    final_loss = float("nan")
    t0 = time.time()

    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        for inputs, targets in loader:
            inputs = helpers.standardize_inputs(inputs.to(DEVICE), stats)
            targets = helpers.standardize_targets(targets.to(DEVICE), stats)
            loss = loss_function(model(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            item = loss.item()
            if math.isnan(item):
                raise ValueError(f"NaN loss at epoch {epoch}")
            total += item * len(inputs)
        final_loss = total / len(train_ds)
        if (epoch + 1) in (1, 5, 10, 25, 50):
            loss_at[f"loss_e{epoch + 1}"] = final_loss
        scheduler.step()

    return time.time() - t0, final_loss, loss_at


def run_one(cfg):
    torch.manual_seed(cfg["seed"])
    numpy.random.seed(cfg["seed"])
    random.seed(cfg["seed"])

    full = load_full_train()
    n = min(cfg["dataset_size"], len(full))
    rows = full[:n]
    tmp_path = f"_train_tmp_{os.getpid()}.csv"
    pandas.DataFrame(rows).to_csv(tmp_path, header=False, index=False)

    try:
        stats = compute_stats(tmp_path, INPUT_SIZE, OUTPUT_SIZE)
        train_ds = ArithmeticDataset(tmp_path, INPUT_SIZE, OUTPUT_SIZE)
        test_ds = ArithmeticDataset(TEST_CSV, INPUT_SIZE, OUTPUT_SIZE)

        model = CalculatorMLP(INPUT_SIZE, OUTPUT_SIZE, tuple(cfg["hidden_layers"])).to(
            DEVICE
        )
        n_params = sum(p.numel() for p in model.parameters())

        train_s, final_loss, loss_at = train_model(model, train_ds, cfg, stats)

        # Eval
        t1 = time.time()
        test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)
        test_pred, test_tgt = evaluate(model, test_loader, DEVICE, stats)

        n_eval = min(TRAIN_EVAL_SUBSAMPLE, len(train_ds))
        train_eval_ds = Subset(train_ds, range(n_eval))
        train_eval_loader = DataLoader(
            train_eval_ds, batch_size=cfg["batch_size"], shuffle=False
        )
        tr_pred, tr_tgt = evaluate(model, train_eval_loader, DEVICE, stats)
        eval_s = time.time() - t1

        test_m = compute_metrics(test_ds, test_pred, test_tgt)
        train_m = compute_metrics(train_eval_ds, tr_pred, tr_tgt)

        return {
            "config_hash": config_hash(cfg),
            "timestamp": time.time(),
            "hidden_layers": layers_str(cfg["hidden_layers"]),
            "n_params": n_params,
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "epochs": cfg["epochs"],
            "dataset_size": n,
            "seed": cfg["seed"],
            "scheduler": cfg.get("scheduler", "cosine"),
            "wall_train_s": train_s,
            "wall_eval_s": eval_s,
            "final_train_loss": final_loss,
            **loss_at,
            "test_within5": test_m["within5"],
            "train_within5": train_m["within5"],
            "gap": test_m["within5"] - train_m["within5"],
            "test_mean": test_m["mean"],
            "test_median": test_m["median"],
            "test_p90": test_m["p90"],
            "test_p99": test_m["p99"],
            "op_+": test_m.get("op_+", 0.0),
            "op_-": test_m.get("op_-", 0.0),
            "op_*": test_m.get("op_*", 0.0),
            "op_/": test_m.get("op_/", 0.0),
            "coef_/_int": test_m.get("coef_/_int", float("nan")),
            "coef_/_a": test_m.get("coef_/_a", float("nan")),
            "coef_/_b": test_m.get("coef_/_b", float("nan")),
            "coef_*_int": test_m.get("coef_*_int", float("nan")),
            "coef_*_a": test_m.get("coef_*_a", float("nan")),
            "coef_*_b": test_m.get("coef_*_b", float("nan")),
            "sign_accuracy": test_m["sign_accuracy"],
        }
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


# --------------------------------------------------------------------------
# Config design
# --------------------------------------------------------------------------


def build_configs():
    baseline = {
        "hidden_layers": [128, 128, 128],
        "lr": 1e-3,
        "batch_size": 256,
        "epochs": 50,
        "dataset_size": 80_000,
        "seed": 42,
        "scheduler": "cosine",
    }

    configs = []

    # 1. Variance probe: how much does the metric move with seed alone?
    for s in (42, 43, 44):
        c = dict(baseline)
        c["seed"] = s
        configs.append(c)

    # 2. Width sweep (depth 3)
    for w in (32, 64, 128, 192, 256, 512):
        c = dict(baseline)
        c["hidden_layers"] = [w, w, w]
        configs.append(c)

    # 3. Depth sweep (width 128)
    for d in (1, 2, 3, 4, 5, 6):
        c = dict(baseline)
        c["hidden_layers"] = [128] * d
        configs.append(c)

    # 4. Dataset size sweep
    for n in (10_000, 25_000, 50_000, 80_000, 160_000, 320_000):
        c = dict(baseline)
        c["dataset_size"] = n
        configs.append(c)

    # 5. Batch size sweep
    for bs in (64, 128, 256, 512):
        c = dict(baseline)
        c["batch_size"] = bs
        configs.append(c)

    # 6. LR sweep
    for lr in (3e-4, 1e-3, 3e-3):
        c = dict(baseline)
        c["lr"] = lr
        configs.append(c)

    # 7. Epoch sweep on two strong architectures
    for epochs in (20, 50, 100):
        for hl in ([128, 128, 128], [192, 192, 192]):
            c = dict(baseline)
            c["hidden_layers"] = list(hl)
            c["epochs"] = epochs
            configs.append(c)

    # 8. Random search over the joint space
    random.seed(1234)
    widths = [32, 64, 128, 256, 512]
    depths = [1, 2, 3, 4, 5]
    sizes = [25_000, 50_000, 80_000, 150_000, 300_000]
    bss = [64, 128, 256, 512]
    lrs = [3e-4, 1e-3, 3e-3]
    for _ in range(120):
        w = random.choice(widths)
        d = random.choice(depths)
        configs.append(
            {
                "hidden_layers": [w] * d,
                "lr": random.choice(lrs),
                "batch_size": random.choice(bss),
                "epochs": 50,
                "dataset_size": random.choice(sizes),
                "seed": 42,
                "scheduler": "cosine",
            }
        )

    # Deduplicate
    seen = set()
    unique = []
    for c in configs:
        h = config_hash(c)
        if h not in seen:
            seen.add(h)
            unique.append(c)
    return unique


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------


def main():
    ensure_fixed_data()

    configs = build_configs()
    print(f"total configs: {len(configs)}")

    # Shuffle run order so thermal throttling doesn't confound with config type.
    random.Random(0).shuffle(configs)

    done = load_done()
    print(f"already done: {len(done)}")

    for i, cfg in enumerate(configs, 1):
        h = config_hash(cfg)
        if h in done:
            continue
        desc = (
            f"{layers_str(cfg['hidden_layers'])} "
            f"lr={cfg['lr']} bs={cfg['batch_size']} "
            f"n={cfg['dataset_size']} ep={cfg['epochs']} "
            f"seed={cfg['seed']}"
        )
        print(f"\n[{i}/{len(configs)}] {h}  {desc}")
        t0 = time.time()
        try:
            row = run_one(cfg)
            append_result(row)
            with open(DONE_LOG, "a") as f:
                f.write(json.dumps({"hash": h, "cfg": cfg}) + "\n")
            elapsed = time.time() - t0
            print(
                f"  done in {elapsed:6.1f}s  "
                f"test_within5={row['test_within5']:.3f}  "
                f"train_within5={row['train_within5']:.3f}  "
                f"loss={row['final_train_loss']:.5f}"
            )
        except Exception as e:
            elapsed = time.time() - t0
            print(f"  FAILED in {elapsed:.1f}s: {type(e).__name__}: {e}")
            with open(FAILURES_LOG, "a") as f:
                f.write(f"=== {h} at {time.time()} ===\n")
                f.write(f"config: {json.dumps(cfg)}\n")
                f.write(traceback.format_exc())
                f.write("\n")


if __name__ == "__main__":
    main()
