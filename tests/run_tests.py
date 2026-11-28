"""Run every test suite with a timeout. Offline, CPU-only, no training.

    python tests/run_tests.py

Each suite runs in its own process so one failure or hang cannot take the rest
down. Exits non-zero if any suite fails or times out.
"""

import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(REPO_ROOT, "tests")

# (script, timeout seconds, one-line description)
SUITES = [
    ("test_equivalence.py", 300, "batched seeds: S=2 seed 0 == S=1"),
    ("test_data.py", 600, "sampler KS, pool, schema, cache key, metric port"),
    ("test_calculator.py", 1800, "one tokenizer, calculator CLI, --test metric"),
]


def main():
    failures = []
    for script, timeout, description in SUITES:
        path = os.path.join(TESTS_DIR, script)
        print(f"\n{'=' * 70}\n{script} — {description}\n{'=' * 70}", flush=True)
        try:
            completed = subprocess.run(
                [sys.executable, path],
                cwd=REPO_ROOT,
                timeout=timeout,
            )
            code = completed.returncode
        except subprocess.TimeoutExpired:
            print(f"[TIMEOUT] {script} exceeded {timeout}s", flush=True)
            failures.append((script, f"timeout after {timeout}s"))
            continue
        if code != 0:
            failures.append((script, f"exit code {code}"))
        else:
            print(f"[OK] {script}", flush=True)

    print(f"\n{'=' * 70}")
    if failures:
        print(f"FAILED: {len(failures)} of {len(SUITES)} suites")
        for script, reason in failures:
            print(f"  - {script}: {reason}")
        return 1
    print(f"All {len(SUITES)} suites passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
