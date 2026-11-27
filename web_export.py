"""Export the calculator checkpoint to JSON for the static web UI.

Run this once after training (or whenever the checkpoint changes):

    python web_export.py                 # -> web/weights.json
    python web_export.py --out web/w.json

The web UI is pure JavaScript and reimplements tokenizer.py, helpers.py and
model.py. To make sure that reimplementation is faithful, this script also
writes ``web/reference.json``: a set of expressions run through the real
PyTorch model, with the full input vector, the raw (unstandardized) output
vector, the decoded prediction and the relative error. ``web_test_parity.py``
checks the JavaScript against it.

Everything written is plain JSON -- no tensors, no pickle -- so the resulting
page is static and needs no server or Python at runtime.
"""

import argparse
import json
import os

import torch

import helpers
import tokenizer
from calculator import (
    INPUT_MAX_MAG,
    INPUT_MIN_MAG,
    RESULT_MAX_MAG,
    RESULT_MIN_MAG,
    encode,
    load_model,
    predict,
    validate,
)

CHECKPOINT = "calculator_model.pt"
WEB_DIR = "web"

# Expressions used to pin down the JavaScript against PyTorch. Chosen to cover
# every operator, both signs of result, and the whole exponent range.
PROBES = [
    "5 * 78", "3 + 4", "0.1 + 0.2", "1 / 7", "1234 * 5678", "999 - 998",
    "2.5e-3 + 3.1", "7.25 - 9.5", "-12.5 + 3", "1e3 / 4.2", "-3 * -4",
    "-2.5 / 0.5", "1e-5 * 1e5", "1e5 / 1e-5", "0.0001 * 99999",
    "6.02e4 - 3.14e-2", "-7.77e2 - 1.23e-4", "88.8 / -1.6", "1024 + 0.5",
    "3.3333 * 3", "50 - 51.25", "2 / 3", "1e-5 + 1e-5", "99999 * 99999",
]


def read_checkpoint(path, device="cpu"):
    """Returns (payload, state_dict as nested python lists)."""
    payload = torch.load(path, map_location=device, weights_only=False)
    tensors = {
        name: tensor.detach().cpu().tolist()
        for name, tensor in payload["state_dict"].items()
    }
    return payload, tensors


def export_weights(payload, tensors):
    config = payload["config"]
    metrics = payload.get("metrics", {})
    return {
        "format_version": payload.get("format_version", 1),
        "saved_at": payload.get("saved_at"),
        "source_checkpoint": CHECKPOINT,
        "input_size": config["input_size"],
        "output_size": config["output_size"],
        "hidden_layers": config["hidden_layers"],
        "dataset_size": config.get("dataset_size"),
        "stats": payload["stats"],
        "metrics": {
            key: metrics[key]
            for key in ("n", "within5", "median", "p90", "p99", "sign_accuracy")
            if key in metrics
        },
        "domain": {
            "input_min_mag": INPUT_MIN_MAG,
            "input_max_mag": INPUT_MAX_MAG,
            "result_min_mag": RESULT_MIN_MAG,
            "result_max_mag": RESULT_MAX_MAG,
        },
        # Ordered [layer_0_weight, layer_0_bias, layer_2_weight, ...] matching
        # the Linear/ReLU alternation of model.CalculatorMLP.
        "state_dict": tensors,
    }


def build_reference(model, payload, stats, device="cpu"):
    """Run the real model over the probe list and record every intermediate."""
    tests = []
    for text in PROBES:
        from calculator import parse_expression

        a, op_index, op_symbol, b = parse_expression(text)
        true_value = validate(a, op_index, b)

        x = encode(a, op_index, b)
        standardized = helpers.standardize_inputs(x.unsqueeze(0), stats)
        with torch.no_grad():
            standardized_out = model(standardized)
        raw = helpers.unstandardize_output(standardized_out, stats)[0]

        predicted, true_value_2, rel_err, _ = predict(model, stats, a, op_index, b, device)
        assert true_value == true_value_2, "calculator.predict disagrees with validate"

        tests.append(
            {
                "expression": text,
                "input_vector": [float(v) for v in x.tolist()],
                "standardized_input": [
                    float(v) for v in standardized[0].tolist()
                ],
                "raw_output": [float(v) for v in raw.tolist()],
                "predicted": float(predicted),
                "true_value": float(true_value),
                "rel_error": float(rel_err),
            }
        )

    rejected = []
    for text in ["1e7 + 1", "5 + 5", "0 * 3", "5 - 5", "2 + 3 * 4", "1 / 0"]:
        try:
            from calculator import parse_expression

            a, op_index, op_symbol, b = parse_expression(text)
            validate(a, op_index, b)
        except Exception as exc:  # InputError, but keep this script import-light
            rejected.append({"expression": text, "reason": str(exc)})

    return {
        "checkpoint": CHECKPOINT,
        "saved_at": payload.get("saved_at"),
        "tests": tests,
        "rejected": rejected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--out-dir", default=WEB_DIR)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.set_num_threads(1)
    payload, tensors = read_checkpoint(args.checkpoint, args.device)
    model, stats, payload = load_model(args.checkpoint, args.device)

    os.makedirs(args.out_dir, exist_ok=True)

    weights = export_weights(payload, tensors)
    weights_path = os.path.join(args.out_dir, "weights.json")
    with open(weights_path, "w") as handle:
        json.dump(weights, handle, separators=(",", ":"))

    # The page loads the weights as a classic script assigning a global, rather
    # than as an ES module. Browsers treat every file:// URL as its own opaque
    # origin and refuse to load module scripts from it ("CORS"), so modules
    # cannot work when index.html is opened straight off disk. Classic scripts
    # are allowed, which is what makes double-clicking the file work.
    module_path = os.path.join(args.out_dir, "weights.js")
    with open(module_path, "w") as handle:
        handle.write(
            "/* Generated by web_export.py from %s -- do not edit by hand. */\n"
            % CHECKPOINT
        )
        handle.write("window.CALCULATOR_WEIGHTS = ")
        json.dump(weights, handle, separators=(",", ":"))
        handle.write(";\n")

    reference = build_reference(model, payload, stats, args.device)
    reference_path = os.path.join(args.out_dir, "reference.json")
    with open(reference_path, "w") as handle:
        json.dump(reference, handle, indent=1)

    n_params = sum(
        len(row) * len(row[0]) if isinstance(row[0], list) else len(row)
        for row in tensors.values()
    )
    print(f"wrote {weights_path}  ({os.path.getsize(weights_path) / 1e6:.2f} MB, "
          f"{n_params:,} parameters)")
    print(f"wrote {module_path}  ({os.path.getsize(module_path) / 1e6:.2f} MB, "
          f"same data as a classic script so file:// works)")
    print(f"wrote {reference_path}  ({len(reference['tests'])} probe cases, "
          f"{len(reference['rejected'])} rejection cases)")


if __name__ == "__main__":
    main()
