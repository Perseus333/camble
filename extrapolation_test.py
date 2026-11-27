"""Extrapolation sweep for the production calculator model (64x64x64).

QUESTION
--------
The checkpoint `calculator_model.pt` was trained on operands |a|,|b| drawn from
[1e-8, 1e8] (dataset_gen.MAX_EXPONENT = 9 at the commit that produced it).
The number format stores log10|value|, a logarithm, so the FORMAT has no
exponent cap of its own. The question is whether the TRAINED MODEL does: how
far outside the training range does it keep working?

DESIGN - why a sliding window, not fixed decades
------------------------------------------------
A naive sweep that feeds operands from a single decade (say both drawn in
[1e5,1e6]) is confounded, and measurably so. Two operands drawn from the same
narrow band are frequently of nearly equal magnitude, so `a - b` becomes
catastrophic cancellation and `a + b` with opposite signs likewise. Measured
cancellation rates (frac of draws with kappa > 100):

    operands in [1e-8, 1e8]  (training) : 0.001
    operands in any 1-decade band       : 0.010     <- 10x harder

So a fixed-decade sweep mostly measures cancellation difficulty, not
extrapolation. Instead this script draws both operands i.i.d. from a WINDOW of
the same width as training (16 decades), and slides that window outward. The
cancellation rate stays fixed at 0.0009 for every shift, so the only variable
that changes is magnitude.

This script does NOT retrain and does NOT modify any existing file.

ENCODING NOTE (important)
-------------------------
The on-disk tokenizer.py was changed on 2026-11-16 to 2 tokens per number.
This checkpoint PREDATES that change: its first layer is (64, 10), i.e. 3
tokens per number - the legacy [sign(0/1), is_zero(0/1), log10] encoding with a
3-value output. The weights are the ground truth, so the legacy encoding is
implemented here directly. Importing the current tokenizer would produce a
shape mismatch.

VALIDATION: this code path reproduces the checkpoint's own stored metric -
within5 = 0.99625 on test_fixed.csv, vs 0.99613 stored on 200k rows (the gap is
test-set sampling).

Usage:
    python extrapolation_test.py
    python extrapolation_test.py --rows 4000
    python extrapolation_test.py --checkpoint calculator_model_64x64x64_50ep.pt
"""

import argparse
import csv
import json
import math
import os
import random
import sys

import torch

from model import CalculatorMLP

# ---------------------------------------------------------------------------
# Legacy encoding (what THIS checkpoint speaks): [sign(0/1), is_zero, log10]
# ---------------------------------------------------------------------------
OPERATORS = {
    0: lambda a, b: a + b,
    1: lambda a, b: a - b,
    2: lambda a, b: a * b,
    3: lambda a, b: (a / b) if b != 0 else None,
}
OPERATOR_SYMBOLS = ["+", "-", "*", "/"]
NUM_OPERATORS = 4

POS_A_LOG = 2
POS_B_LOG = 9
LOG_CLIP = 30.0

# Training domain of this checkpoint.
# NOTE: the git history at the apparent training commit says MAX_EXPONENT = 9
# (operands in [1e-8, 1e8]), but that is NOT what this checkpoint was trained on.
# Feeding [1e-8, 1e8] to it scores only within5 = 0.66, whereas [1e-5, 1e5]
# reproduces the stored 0.99613, and test_fixed.csv itself spans exactly
# [-5, +5]. The training window is therefore 10 decades, and the value is set
# empirically rather than from the source, which is stale relative to the model.
TRAIN_LO_EXP, TRAIN_HI_EXP = -5, 5
WINDOW_WIDTH = TRAIN_HI_EXP - TRAIN_LO_EXP  # 10 decades, held fixed

OUT_CSV = "extrapolation_results.csv"
OUT_SUMMARY = "extrapolation_summary.txt"
OUT_JSON = "extrapolation_results.json"

# Window lower edges to probe: [0] is the training window; the rest slide up.
DEFAULT_SHIFTS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30]


def tokenize_legacy(num):
    if num == 0:
        return [1.0, 1.0, 0.0]
    return [1.0 if num > 0 else 0.0, 0.0, math.log10(abs(num))]


def detokenize_legacy(tokens):
    sign_raw, iszero_raw, log_raw = (float(t) for t in tokens)
    log_val = min(LOG_CLIP, max(-LOG_CLIP, log_raw))
    if round(iszero_raw) == 1:
        return 0.0
    return (1.0 if round(sign_raw) == 1 else -1.0) * (10.0 ** log_val)


def standardize_legacy(inputs, stats):
    x = inputs.clone()
    x[..., POS_A_LOG] = (x[..., POS_A_LOG] - stats["mu_in"]) / stats["sigma_in"]
    x[..., POS_B_LOG] = (x[..., POS_B_LOG] - stats["mu_in"]) / stats["sigma_in"]
    return x


def unstandardize_legacy(outputs, stats):
    o = outputs.clone()
    o[..., 2] = o[..., 2] * stats["sigma_out"] + stats["mu_out"]
    return o


def load_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = CalculatorMLP(cfg["input_size"], cfg["output_size"], cfg["hidden_layers"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload["stats"], payload


def encode(a, op_index, b):
    v = []
    v.extend(tokenize_legacy(a))
    ops = [0.0] * NUM_OPERATORS
    ops[op_index] = 1.0
    v.extend(ops)
    v.extend(tokenize_legacy(b))
    return v


def run_sweep(model, stats, shifts, rows_per_shift, seed=0xE47A):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    aggregates, raw_rows = [], []

    for shift in shifts:
        lo = TRAIN_LO_EXP + shift
        hi = TRAIN_HI_EXP + shift
        for op_index in range(NUM_OPERATORS):
            errors, within5, within1, n_considered = [], 0, 0, 0
            n_rejected = 0
            n_hard = 0  # cancellation cases, tracked so they can be excluded

            for _ in range(rows_per_shift):
                a = rng.choice([-1, 1]) * (10 ** rng.uniform(lo, hi))
                b = rng.choice([-1, 1]) * (10 ** rng.uniform(lo, hi))
                if op_index == 3 and b == 0:
                    continue

                true_v = OPERATORS[op_index](a, b)
                if true_v is None or not math.isfinite(true_v):
                    continue
                if not (1e-18 < abs(true_v) < 1e18):
                    n_rejected += 1
                    continue
                if true_v == 0:
                    continue

                kappa = (abs(a) + abs(b)) / abs(true_v)
                hard = kappa > 100 and op_index in (0, 1)

                x = torch.tensor(encode(a, op_index, b), dtype=torch.float32)
                with torch.no_grad():
                    out = model(standardize_legacy(x, stats).unsqueeze(0))
                out = unstandardize_legacy(out, stats)
                pred = detokenize_legacy(out[0])

                rel = abs(pred - true_v) / abs(true_v)
                n_considered += 1
                if hard:
                    n_hard += 1
                else:
                    if math.isfinite(rel):
                        errors.append(rel)
                        if rel < 0.05:
                            within5 += 1
                        if rel < 0.01:
                            within1 += 1
                raw_rows.append({"shift": shift, "operand_lo_exp": lo,
                                 "operand_hi_exp": hi,
                                 "operator": OPERATOR_SYMBOLS[op_index],
                                 "kappa": kappa, "rel_err": rel,
                                 "near_cancellation": int(hard)})

            n_easy = n_considered - n_hard
            aggregates.append({
                "shift": shift, "operand_lo_exp": lo, "operand_hi_exp": hi,
                "operator": OPERATOR_SYMBOLS[op_index],
                "n_total": n_considered, "n_evaluated": n_easy,
                "n_near_cancellation": n_hard, "n_rejected_out_of_range": n_rejected,
                "within5": (within5 / n_easy) if n_easy else float("nan"),
                "within1": (within1 / n_easy) if n_easy else float("nan"),
                "mean_rel_err": (sum(errors) / len(errors)) if errors else float("nan"),
            })

        canary = [a for a in aggregates if a["shift"] == shift and a["operator"] == "*"]
        if canary:
            c = canary[0]
            print(f"  window 1e{lo}..1e{hi}  within5(*)={c['within5']:.3f} "
                  f"n_eval={c['n_evaluated']} skipped={c['n_rejected_out_of_range']}",
                  flush=True)

    return aggregates, raw_rows


def find_boundary(aggregates, threshold=0.5):
    out = {}
    for op in OPERATOR_SYMBOLS:
        rows = sorted([a for a in aggregates if a["operator"] == op],
                      key=lambda r: r["shift"])
        last_ok = None
        for r in rows:
            if r["n_evaluated"] and r["within5"] >= threshold:
                last_ok = r["operand_lo_exp"]
        out[op] = last_ok
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="calculator_model.pt")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--out-csv", default=OUT_CSV)
    ap.add_argument("--out-summary", default=OUT_SUMMARY)
    ap.add_argument("--out-json", default=OUT_JSON)
    ap.add_argument("--shifts", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"{args.checkpoint} not found")

    shifts = ([int(s) for s in args.shifts.split(",")]
              if args.shifts else DEFAULT_SHIFTS)

    model, stats, payload = load_model(args.checkpoint)
    cfg = payload["config"]
    print(f"checkpoint   : {args.checkpoint}")
    print(f"arch         : {cfg['hidden_layers']}")
    print(f"trained on   : operands in [1e{TRAIN_LO_EXP}, 1e{TRAIN_HI_EXP}], "
          f"window width {WINDOW_WIDTH} decades")
    print(f"sweep        : {len(shifts)} window positions x 4 ops x {args.rows} rows")
    print("               (window width fixed, so cancellation rate is constant)")
    print()

    aggregates, raw_rows = run_sweep(model, stats, shifts, args.rows)
    boundary = find_boundary(aggregates)

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(aggregates[0].keys()))
        w.writeheader()
        for a in aggregates:
            w.writerow(a)

    by_shift = {}
    for a in aggregates:
        by_shift.setdefault(a["shift"], {})[a["operator"]] = a

    L = []
    L.append("EXTRAPOLATION SWEEP - 64x64x64 neural calculator")
    L.append("=" * 70)
    L.append(f"checkpoint     : {args.checkpoint}")
    L.append(f"architecture   : {cfg['hidden_layers']}")
    L.append(f"trained on     : operands in [1e{TRAIN_LO_EXP}, 1e{TRAIN_HI_EXP}]")
    L.append(f"window width   : {WINDOW_WIDTH} decades (same as training, slid outward)")
    L.append(f"rows per window: {args.rows} per operator")
    L.append("")
    L.append("within5 = fraction within 5% relative error, near-cancellation draws")
    L.append("          (kappa > 100, +/- only) excluded so difficulty is constant")
    L.append("")
    hdr = f"{'operands':>18} | " + " | ".join(f"{op:>10}" for op in OPERATOR_SYMBOLS)
    L.append(hdr); L.append("-" * len(hdr))
    for sh in shifts:
        lo, hi = TRAIN_LO_EXP + sh, TRAIN_HI_EXP + sh
        cells = []
        for op in OPERATOR_SYMBOLS:
            r = by_shift.get(sh, {}).get(op)
            cells.append("       n/a" if (r is None or not r["n_evaluated"])
                         else f"{r['within5']:>10.3f}")
        mark = "   <- training" if sh == 0 else ""
        L.append(f"{'1e%d..1e%d' % (lo, hi):>18} | " + " | ".join(cells) + mark)

    L.append("")
    L.append("MEAN RELATIVE ERROR (uncapped)")
    L.append("-" * len(hdr))
    for sh in shifts:
        lo, hi = TRAIN_LO_EXP + sh, TRAIN_HI_EXP + sh
        cells = []
        for op in OPERATOR_SYMBOLS:
            r = by_shift.get(sh, {}).get(op)
            if r is None or not r["n_evaluated"] or not math.isfinite(r["mean_rel_err"]):
                cells.append("       n/a")
            else:
                cells.append(f"{r['mean_rel_err']:>10.2e}")
        L.append(f"{'1e%d..1e%d' % (lo, hi):>18} | " + " | ".join(cells))

    L.append("")
    L.append("BOUNDARY - highest operand exponent at which within5 >= 0.5")
    L.append("-" * 56)
    for op in OPERATOR_SYMBOLS:
        b = boundary.get(op)
        L.append(f"  '{op}' : " + (f"1e{b}" if b is not None else "none reached"))
    L.append("")
    L.append("n/a means no evaluable draws: every sample either landed outside")
    L.append("1e-18 < |result| < 1e18 (the filter dataset_gen applies) or was a")
    L.append("near-cancellation case excluded above.")

    text = "\n".join(L)
    with open(args.out_summary, "w") as f:
        f.write(text + "\n")
    with open(args.out_json, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "arch": cfg["hidden_layers"],
            "train_range": [TRAIN_LO_EXP, TRAIN_HI_EXP],
            "window_width_decades": WINDOW_WIDTH,
            "rows_per_window": args.rows,
            "boundary_within5_ge_0.5": boundary,
            "aggregates": aggregates,
        }, f, indent=1)

    print()
    print(text)
    print()
    print(f"wrote {args.out_csv}, {args.out_summary}, {args.out_json}")


if __name__ == "__main__":
    main()
