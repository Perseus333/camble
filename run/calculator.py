"""Interactive terminal calculator backed by the trained MLP.

Loads a .pt checkpoint written by train.py, reads expressions like
`5 * 78`, pushes them through the neural network, and prints the result along
with how long the forward pass took and how wrong it was.

Usage:
    python run/calculator.py                     # interactive prompt
    python run/calculator.py "5 * 78"            # one-shot
    python run/calculator.py --checkpoint m.pt   # a specific checkpoint
    python run/calculator.py --demo              # built-in examples
    python run/calculator.py --test              # full accuracy on the held-out CSV

Input rules (enforced, because the model only ever saw this domain):
    * exactly one binary operation, one of  +  -  *  /
    * both operands are plain real numbers (int/float/scientific notation)
    * each operand's magnitude must lie in [1e-5, 1e5]  -- the range the
      training generator samples from (dataset_gen.MAX_EXPONENT - 1 = 5)
    * nothing may be zero: not an operand, not a divisor, and not the result.
      Zero has no token in the encoding, so there is no way to hand one to the
      model or to print one back
    * the exact result must satisfy 1e-18 < |result| < 1e18, matching the
      filter the training generator applies when creating rows
"""

import argparse
import os
import re
import sys
import time

import torch

import helpers
import tokenizer
from calculator_model import CalculatorMLP

# Pin the interop pool too: it defaults to the core count and causes
# contention on this tiny model. Must precede any parallel work.
torch.set_num_interop_threads(1)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT = os.path.join(REPO_ROOT, "results", "calculator_model.pt")

# --- domain limits, taken from dataset_gen.py ------------------------------
# create_entry() samples log10|value| ~ U(-(MAX_EXPONENT-1), +(MAX_EXPONENT-1)),
# i.e. |value| in [1e-5, 1e5], and rejects results outside 1e-18..1e18.
INPUT_MIN_MAG = 1e-5
INPUT_MAX_MAG = 1e5
RESULT_MIN_MAG = 1e-18
RESULT_MAX_MAG = 1e18

OPS = {"+": 0, "-": 1, "*": 2, "/": 3, "x": 2, "X": 2, "×": 2, "÷": 3}
OP_NAMES = {0: "+", 1: "-", 2: "*", 3: "/"}

# A real number: optional sign, digits with optional decimal point, optional
# exponent. Deliberately does NOT accept inf/nan/hex/underscores.
NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
# Exactly one operator, anchored at both ends, so "5*78*2" and "(5+3)*2" fail.
EXPR_RE = re.compile(rf"^\s*({NUMBER})\s*([+\-*/xX×÷])\s*({NUMBER})\s*$")


class InputError(Exception):
    """Raised when an expression is outside the domain the model was trained on."""


def load_model(path=CHECKPOINT, device="cpu"):
    if not os.path.exists(path):
        sys.exit(f"{path} not found.\nTrain it first:  python run/train.py")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        sys.exit(f"--device {device} requested but CUDA is not available")
    # weights_only=False: this file holds plain dicts + tensors we wrote ourselves.
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = payload["config"]
    model = CalculatorMLP(cfg["input_size"], cfg["output_size"], cfg["hidden_layers"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    model.to(device)
    return model, payload["stats"], payload


def encode(a, op_index, b):
    """Build the input vector, matching dataset_gen.create_entry()."""
    tokens = []
    tokens.extend(tokenizer.tokenize_num(a))
    tokens.extend(tokenizer.tokenize_operator(op_index))
    tokens.extend(tokenizer.tokenize_num(b))
    return torch.tensor(tokens, dtype=torch.float32)


def parse_expression(text):
    """Text -> (a, op_index, op_symbol, b). Raises InputError with a reason."""
    text = text.strip()
    if not text:
        raise InputError("empty input")

    match = EXPR_RE.match(text)
    if not match:
        # Give a specific reason where we can.
        if len(re.findall(r"[+\-*/xX×÷]", text)) > 1:
            raise InputError(
                "more than one operation — the model only handles a single "
                "binary operation, e.g. 5 * 78"
            )
        raise InputError(
            f"could not parse {text!r} — expected something like  5 * 78"
        )

    a_str, op_symbol, b_str = match.groups()
    try:
        a = float(a_str)
        b = float(b_str)
    except ValueError:
        raise InputError(f"could not read numbers from {text!r}")

    if a != a or b != b or a in (float("inf"), float("-inf")) or b in (
        float("inf"),
        float("-inf"),
    ):
        raise InputError("operands must be finite numbers")

    return a, OPS[op_symbol], op_symbol, b


def validate(a, op_index, b):
    """Check the operands AND the result against the training domain.

    Everything the generator would never emit is rejected here, so the model is
    never asked to extrapolate. Zero is rejected at every point it could enter:
    as an operand, as a divisor, or as the exact result. It has no token in the
    encoding, so there is nothing the model could be asked to predict anyway.
    """
    a_abs, b_abs = abs(a), abs(b)

    for name, value, magnitude in (("first", a, a_abs), ("second", b, b_abs)):
        if magnitude == 0:
            raise InputError(
                f"{name} operand is exactly zero — zero has no token in the "
                f"encoding (a number is [sign, log10|value|] and log10(0) is "
                f"undefined), so the model cannot be asked for one"
            )
        if not (INPUT_MIN_MAG <= magnitude <= INPUT_MAX_MAG):
            raise InputError(
                f"{name} operand {value:g} is outside the trained input range "
                f"[{INPUT_MIN_MAG:g}, {INPUT_MAX_MAG:g}] "
                f"(its magnitude is {magnitude:.3g})"
            )

    if op_index == 3 and b == 0:
        raise InputError("division by zero")

    result = tokenizer.OPERATORS[op_index](a, b)
    if result == 0:
        # e.g. 5 - 5. The generator rejects |result| <= 1e-18, and with the
        # is_zero token gone a zero result is not even encodable.
        raise InputError(
            "the true result is exactly zero — zero is not representable in "
            "this encoding, and the generator rejects these rows, so the model "
            "has never seen one"
        )
    if not (RESULT_MIN_MAG < abs(result) < RESULT_MAX_MAG):
        raise InputError(
            f"the true result {result:.6g} falls outside the range the "
            f"generator keeps ({RESULT_MIN_MAG:g} .. {RESULT_MAX_MAG:g}), "
            f"so the model was never trained on cases like this"
        )
    return result


def predict(model, stats, a, op_index, b, device="cpu"):
    """Run the network. Returns (predicted, true_value, rel_err, seconds)."""
    x = encode(a, op_index, b).unsqueeze(0).to(device)
    x = helpers.standardize_inputs(x, stats)
    with torch.no_grad():
        t0 = time.perf_counter()
        raw = model(x)
        elapsed = time.perf_counter() - t0
    raw = helpers.unstandardize_output(raw, stats)[0]

    # [sign(0/1), log10|value|]. The log is floored at LOG10_MIN, so a head at
    # the floor decodes to zero — which is an error, not a class.
    predicted = tokenizer.detokenize_num(helpers.tokens_from_vector(raw.tolist()))

    true_value = tokenizer.OPERATORS[op_index](a, b)
    rel_err = abs(predicted - true_value) / abs(true_value)
    return predicted, true_value, rel_err, elapsed


def _fmt(value):
    """repr-style formatting so 3 vs 3.0000001 stay distinguishable."""
    return f"{value:.10g}"


def format_result(a, op_symbol, b, predicted, true_value, rel_err, elapsed):
    lines = [f"  {_fmt(a)} {op_symbol} {_fmt(b)}"]
    lines.append(f"    model says : {predicted:.6g}")
    lines.append(f"    exact      : {true_value:.10g}")

    if rel_err < 1e-12:
        verdict = "exact"
    elif rel_err < 0.05:
        verdict = "within 5%"
    elif rel_err < 0.5:
        verdict = "off by more than 5%"
    else:
        verdict = "BADLY off"
    lines.append(f"    rel. error : {rel_err:.4%}  ({verdict})")
    lines.append(f"    forward pass: {elapsed * 1e6:.1f} us")
    return "\n".join(lines)


def run_expression(text, model, stats, device="cpu"):
    """Parse, validate, predict, print. Returns a result tuple or None."""
    try:
        a, op_index, op_symbol, b = parse_expression(text)
        validate(a, op_index, b)
    except InputError as exc:
        print(f"  rejected: {exc}")
        return None

    predicted, true_value, rel_err, elapsed = predict(
        model, stats, a, op_index, b, device
    )
    print(format_result(a, op_symbol, b, predicted, true_value, rel_err, elapsed))
    return predicted, true_value, rel_err


def interactive(model, stats, payload, device):
    cfg = payload["config"]
    metrics = payload.get("metrics", {})
    print("=" * 64)
    print("  Epic Calculator — interactive (neural network)")
    print("=" * 64)
    print(f"  model        : {'x'.join(map(str, cfg['hidden_layers']))} MLP, "
          f"{cfg.get('dataset_size', 0):,} training rows")
    print(f"  trained      : {payload.get('saved_at', 'unknown')}")
    print(f"  test within5 : {metrics.get('within5', float('nan')):.4f}")
    print()
    print(f"  accepted     : one operation (+ - * /), operands with magnitude in "
          f"[{INPUT_MIN_MAG:g}, {INPUT_MAX_MAG:g}]")
    print("  examples     : 5 * 78   |   -12.5 + 3   |   1e3 / 4.2")
    print("  commands     : q quit, h help, e examples, d domain")
    print("=" * 64)

    while True:
        try:
            text = input("\ncalc> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return
        if not text:
            continue
        low = text.lower()
        if low in ("q", "quit", "exit"):
            print("bye")
            return
        if low in ("h", "help"):
            print("  Type a single binary operation between two numbers, e.g.")
            print("    5 * 78        -12.5 + 3        1e3 / 4.2        2.5 - 0.001")
            print(f"  Operand magnitude must be in [{INPUT_MIN_MAG:g}, {INPUT_MAX_MAG:g}].")
            print("  Commands: q quit, h help, e examples, d domain")
            continue
        if low in ("e", "examples"):
            demo(model, stats, device)
            continue
        if low in ("d", "domain"):
            print_domain()
            continue
        run_expression(text, model, stats, device)


def print_domain():
    print("  Domain the model was trained on (from dataset_gen.py):")
    print(f"    operands  : |a|, |b| in [{INPUT_MIN_MAG:g}, {INPUT_MAX_MAG:g}], "
          f"log-uniform")
    print(f"    operators : +  -  *  /   (exactly one per expression)")
    print(f"    results   : {RESULT_MIN_MAG:g} < |result| < {RESULT_MAX_MAG:g}")
    print("    zero      : not representable — no zero operand, no zero result")
    print("  Anything outside this is rejected rather than extrapolated.")


def demo(model, stats, device):
    print("  --- examples inside the trained domain ---")
    for text in ["5 * 78", "3 + 4", "0.1 + 0.2", "1 / 7", "1234 * 5678",
                 "999 - 998", "2.5e-3 + 3.1"]:
        run_expression(text, model, stats, device)
    print("  --- examples that get rejected ---")
    for text in ["1e7 + 1", "5 + 5", "0 * 3", "5 - 5", "2 + 3 * 4"]:
        run_expression(text, model, stats, device)

def accuracy_check(model, stats, device):
    """Full, honest accuracy on the held-out reference CSV.

    Reuses the same metric the trainer reports, so the number printed here and
    the number in the checkpoint's config come from one implementation.
    """
    import evaluate
    from torch.utils.data import DataLoader

    testing_csv = os.path.join(REPO_ROOT, "data", "test_fixed.csv")
    if not os.path.exists(testing_csv):
        sys.exit(
            f"{testing_csv} not found — cannot run --test (the reference "
            f"held-out set lives in data/)"
        )
    input_size = 2 * tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS
    # stats=None: the metric recomputes the exact answer from the raw input
    # tokens via helpers.exact_result, so it must see raw inputs, not
    # standardized ones. evaluate() standardizes internally for the forward
    # pass and un-standardizes both predictions and targets on the way out.
    ds = helpers.ArithmeticDataset(testing_csv, input_size, tokenizer.TOKENS_PER_NUMBER)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    t0 = time.perf_counter()
    predictions, targets = evaluate.evaluate(model, loader, device, stats)
    elapsed = time.perf_counter() - t0
    metrics = evaluate.compute_metrics(ds, predictions, targets)
    evaluate.print_metrics(metrics, label="test")
    print(f"\n  {len(ds):,} rows in {elapsed:.2f}s "
          f"({elapsed / len(ds) * 1e6:.1f} us/row)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expression", nargs="?", help="evaluate one expression and exit")
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--demo", action="store_true", help="run built-in examples")
    parser.add_argument("--test", action="store_true", help="accuracy on the held-out CSV")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model, stats, payload = load_model(args.checkpoint, args.device)

    if args.test:
        accuracy_check(model, stats, args.device)
    elif args.demo:
        demo(model, stats, args.device)
    elif args.expression:
        run_expression(args.expression, model, stats, args.device)
    else:
        interactive(model, stats, payload, args.device)


if __name__ == "__main__":
    main()
