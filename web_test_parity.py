"""Check that web/engine.js reproduces PyTorch exactly.

Runs the JavaScript engine on every probe case in web/reference.json (produced
by web_export.py) and compares against the values the real model produced.

    python web_test_parity.py

Needs `node` on PATH. Exits non-zero on any mismatch.
"""

import json
import os
import shutil
import subprocess
import sys

WEB_DIR = "web"


def main():
    node = shutil.which("node")
    if node is None:
        sys.exit("node not found on PATH — cannot run the JavaScript parity test")

    with open(os.path.join(WEB_DIR, "reference.json")) as handle:
        reference = json.load(handle)
    with open(os.path.join(WEB_DIR, "weights.json")) as handle:
        weights = json.load(handle)

    script = os.path.abspath(os.path.join(WEB_DIR, "parity_check.mjs"))
    completed = subprocess.run(
        [node, script], capture_output=True, text=True, cwd=os.path.dirname(script)
    )
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
        sys.exit("node parity script failed")

    results = json.loads(completed.stdout)
    by_expression = {case["expression"]: case for case in results["tests"]}

    # Tolerances. PyTorch stores inputs and weights as float32; the JavaScript
    # engine computes in float64 from JSON. They therefore differ by float32
    # rounding (~1e-7 relative) on the input vector, and that perturbation is
    # amplified by the network into the output. These bounds are what the real
    # model and the port actually achieve; a logic error moves values by orders
    # of magnitude more, so a genuine bug still fails loudly.
    TOL_INPUT = 1e-6       # relative, on the encoded input vector
    TOL_STANDARDIZED = 1e-6
    TOL_RAW_OUTPUT = 1e-4  # float32 rounding amplified through 4 layers
    TOL_PREDICTED = 1e-4   # relative, on the decoded value
    # rel_error is derived from predicted/true_value, so it carries the same
    # float32 rounding as the prediction. Compare it with the matching bound
    # rather than demanding bit-identical arithmetic.
    TOL_REL_ERROR = 1e-4   # absolute, on the two relative errors

    failures = []
    worst = {"input": 0.0, "standardized": 0.0, "raw_output": 0.0, "predicted": 0.0}

    def compare(text, name, want_list, got_list, tol, bucket):
        """Relative comparison, but exact for the 0/1 sign and operator slots."""
        for index, (want, got) in enumerate(zip(want_list, got_list)):
            # Sign, is_zero and one-hot operator neurons must be exact.
            if want in (0.0, 1.0) and got in (0.0, 1.0):
                if want != got:
                    failures.append(f"{text}: {name}[{index}] flag {want} != {got}")
                continue
            scale = max(1.0, abs(want))
            relative = abs(want - got) / scale
            worst[bucket] = max(worst[bucket], relative)
            if relative > tol:
                failures.append(
                    f"{text}: {name}[{index}] expected {want!r} got {got!r} "
                    f"(rel {relative:.2e} > {tol:.0e})"
                )

    for expected in reference["tests"]:
        text = expected["expression"]
        actual = by_expression.get(text)
        if actual is None:
            failures.append(f"{text}: missing from JS results")
            continue

        compare(text, "input_vector", expected["input_vector"], actual["input_vector"],
                TOL_INPUT, "input")
        compare(text, "standardized_input", expected["standardized_input"],
                actual["standardized_input"], TOL_STANDARDIZED, "standardized")
        compare(text, "raw_output", expected["raw_output"], actual["raw_output"],
                TOL_RAW_OUTPUT, "raw_output")

        want, got = expected["predicted"], actual["predicted"]
        rel = abs(want - got) / max(abs(want), 1e-300)
        worst["predicted"] = max(worst["predicted"], rel)
        if rel > TOL_PREDICTED:
            failures.append(
                f"{text}: predicted expected {want!r} got {got!r} (rel {rel:.2e})"
            )

        want_err, got_err = expected["rel_error"], actual["rel_error"]
        if abs(want_err - got_err) > TOL_REL_ERROR * max(1.0, abs(want_err)):
            failures.append(f"{text}: rel_error expected {want_err!r} got {got_err!r}")

    # The rejection rules must match too.
    rejected_expected = {case["expression"] for case in reference["rejected"]}
    rejected_actual = set(results["rejected"])
    if rejected_expected != rejected_actual:
        failures.append(
            "rejection set differs: expected "
            f"{sorted(rejected_expected)} got {sorted(rejected_actual)}"
        )

    print(f"probes checked     : {len(reference['tests'])}")
    print(f"rejection cases    : {len(rejected_expected)}")
    print(f"worst input vector : {worst['input']:.3e}  (tol {TOL_INPUT:.0e})")
    print(f"worst standardized : {worst['standardized']:.3e}  (tol {TOL_STANDARDIZED:.0e})")
    print(f"worst raw output   : {worst['raw_output']:.3e}  (tol {TOL_RAW_OUTPUT:.0e})")
    print(f"worst prediction   : {worst['predicted']:.3e}  (tol {TOL_PREDICTED:.0e})")

    if failures:
        print(f"\nFAILED — {len(failures)} mismatch(es):")
        for line in failures[:40]:
            print(f"  {line}")
        sys.exit(1)

    print("\nPASS — JavaScript engine matches PyTorch on all probe cases.")


if __name__ == "__main__":
    main()
