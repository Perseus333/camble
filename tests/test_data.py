"""Three tests that would have caught the blockers.

test_buffers_and_pool — consecutive online buffers differ; 640k pool has
                        no duplicate rows.
test_ks              — two-sample KS of the online sampler vs train_fixed.csv
                        on all 10 columns.
test_schema          — every row written to a shard has the same columns,
                        even when the dicts provided have different keys.
test_metric_port     — new compute_metrics agrees with old evaluate on a
                        fixed prediction batch (needs old files present).
"""

import os
import sys
import tempfile

import numpy as np
import torch

# The modules under test live in run/ ; reference data lives in data/. Both are
# anchored explicitly. An earlier revision shipped stale truncated copies (5k/1k
# rows, generated at MAX_EXPONENT=5 => inputs +-4 decades) next to the code, and
# bare relative defaults silently picked those up, making the KS test fail
# against the wrong distribution.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(REPO_ROOT, "run")
DATA_DIR = os.path.join(REPO_ROOT, "data")
REF_TRAIN_CSV = os.path.join(DATA_DIR, "train_fixed.csv")
REF_TEST_CSV = os.path.join(DATA_DIR, "test_fixed.csv")

if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

import common as C
import data as D
import metrics as MET
import training as T
import tokenizer
from tokenizer import LOG10_MIN as ILOG10_MIN


def test_buffers_and_pool():
    # Online: consecutive refills must differ
    sampler = T.OnlineSampler([42], 16, 0.0, device="cpu", buffer_steps=4)
    first_buf = sampler.sample()[0][0].clone()
    for _ in range(3):
        sampler.sample()
    second_buf = sampler.sample()[0][0].clone()
    assert (first_buf - second_buf).abs().max().item() > 1e-4, (
        "online sampler repeated its buffer"
    )

    # Pool: 640k rows must have no duplicate rows
    inp, _ = D.generate_pool([42], 640_000, device="cpu", chunk=100_000)
    flat = inp[0].contiguous().view(640_000, -1)
    # Hash each row
    row_bytes = flat.numpy().tobytes()
    stride = flat.shape[1] * 4
    seen = set()
    for i in range(640_000):
        h = row_bytes[i * stride : (i + 1) * stride]
        if h in seen:
            raise AssertionError(f"duplicate pool row at index {i}")
        seen.add(h)
    print(f"[test_buffers_and_pool] OK ({len(seen)} unique rows)")


def test_ks(csv_path=None, n=200_000):
    csv_path = csv_path or REF_TRAIN_CSV
    if not os.path.exists(csv_path):
        print(f"[test_ks] skip — {csv_path} not present")
        return
    report = D.ks_test_vs_csv(csv_path, n=n, device="cpu")
    bad_cols = [c for c in report["columns"] if not c["ok"]]
    print(
        f"[test_ks] op_ok={report['op_ok']}  z_ok={report['z_ok']}  "
        f"bad_cols={[c['col'] for c in bad_cols]}"
    )
    print(f"  op_ref={report['op_ref']}  op_fresh={report['op_fresh']}")
    assert report["passed"], (
        "KS test failed — online sampler differs from train_fixed.csv"
    )


def test_schema():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shard.csv")
        full_row = {c: 1.0 for c in C.RUN_COLUMNS}
        sparse_row = {"seed": 2.0, "within5": 0.5}  # most keys missing
        C.append_rows(path, [full_row], C.RUN_COLUMNS)
        C.append_rows(path, [sparse_row], C.RUN_COLUMNS)

        import pandas as pd

        df = pd.read_csv(path)
        assert list(df.columns) == C.RUN_COLUMNS, f"column mismatch: {list(df.columns)}"
        assert df.loc[1, "seed"] == 2.0
        assert df.loc[1, "within5"] == 0.5
        assert pd.isna(df.loc[1, "lr"]), "missing field should be NaN"

        # Restart safety: no duplicate header even after re-opening
        C.append_rows(path, [full_row], C.RUN_COLUMNS)
        df2 = pd.read_csv(path)
        assert len(df2) == 3, f"row count wrong: {len(df2)}"
        assert list(df2.columns) == C.RUN_COLUMNS
    print("[test_schema] OK")


def test_reference_paths():
    """Regression: reference CSVs must resolve to data/, not to stale
    truncated copies sitting next to the code.

    This is the bug that made the KS test fail and built T_legacy from a
    1k-row/+-4-decade file while check-gate compared against v1 numbers
    measured on the real 20k/+-5 set.
    """
    import pandas as pd

    import sweep as H

    # 1. Paths must be absolute and point at data/.
    for name, path in (("T_LEGACY_CSV", H.T_LEGACY_CSV),
                       ("TRAIN_LEGACY_CSV", H.TRAIN_LEGACY_CSV)):
        assert os.path.isabs(path), f"{name} is not absolute: {path}"
        assert os.path.dirname(path) == DATA_DIR, (
            f"{name} does not live in data/: {path}"
        )

    # 2. The files must have the reference sizes, not the stale copies'.
    test_rows = len(pd.read_csv(H.T_LEGACY_CSV, header=None))
    train_rows = len(pd.read_csv(H.TRAIN_LEGACY_CSV, header=None))
    assert test_rows == 20_000, f"test_fixed.csv has {test_rows} rows, expected 20000"
    assert train_rows == 160_000, (
        f"train_fixed.csv has {train_rows} rows, expected 160000"
    )

    # 3. The cached test sets must actually exist and be built from those files.
    #    (Presence check only — building them is minutes of CPU.)
    obj = _cached_test_sets()
    if obj is not None:
        n_legacy = obj["T_legacy"]["inputs"].size(0)
        assert n_legacy == test_rows, (
            f"cached T_legacy has {n_legacy} rows but {H.T_LEGACY_CSV} has "
            f"{test_rows} — cache was built from a different file and must be "
            f"invalidated (check data_signature covers reference files)"
        )
        lo = obj["T_legacy"]["inputs"][:, 2].min().item()
        hi = obj["T_legacy"]["inputs"][:, 2].max().item()
        assert lo > -5.5 and hi < 5.5, (
            f"cached T_legacy log10|a| spans [{lo:.2f}, {hi:.2f}] — outside the "
            f"expected +-5 decade range"
        )
        print(f"  cached T_legacy: {n_legacy} rows, log10|a| in [{lo:.2f}, {hi:.2f}]")

    print(f"[test_reference_paths] OK (test={test_rows}, train={train_rows})")


def _cached_test_sets():
    try:
        import sweep as H
        import torch

        path = H._test_sets_path()
        if not os.path.exists(path):
            return None
        return torch.load(path, map_location="cpu")
    except Exception:
        return None


def test_cache_key_covers_reference_files():
    """The cache key must change if a reference CSV changes, otherwise a stale
    cache is silently reused after the reference data is swapped."""
    import sweep as H

    sig = C.data_signature()
    assert sig == C.data_signature(), "data_signature is not deterministic"
    assert len(sig) == 8

    # Every reference file must contribute to the key.
    fps = [C._file_fingerprint(p) for p in C.REFERENCE_FILES]
    assert all(":missing" not in f for f in fps), f"missing reference file: {fps}"
    assert len(set(fps)) == len(fps), "reference files are not distinguished in key"

    # The cached test-set path must embed the signature.
    path = H._test_sets_path()
    assert sig in path, f"cache path {path} does not embed signature {sig}"
    print(f"[test_cache_key_covers_reference_files] OK (sig={sig})")


def test_metric_port(csv_path=None, n=2000):
    """The v2 metric must agree with an independent slow reference.

    The original version of this test compared against the v1
    `evaluate.compute_metrics`. That comparison is no longer possible: the
    repository now has exactly one tokenizer and one evaluator, and the
    reference CSVs are 10-column / 2-token, matching both. The is_zero token
    has been removed, so the layout is [sign, log10|value|].

    This test recomputes `within5` and `sign_accuracy` directly from the CSV
    with plain Python + float64, and checks the vectorized metric against it.
    That is the property the original test existed to protect.
    """
    import csv

    csv_path = csv_path or REF_TEST_CSV
    if not os.path.exists(csv_path):
        raise AssertionError(f"reference CSV missing: {csv_path}")

    rows = []
    with open(csv_path) as handle:
        for index, row in enumerate(csv.reader(handle)):
            if index >= n:
                break
            rows.append([float(v) for v in row])
    assert rows, f"no rows read from {csv_path}"

    raw = np.asarray(rows, dtype=np.float64)
    inputs = torch.from_numpy(raw[:, :8].astype(np.float32))
    targets = torch.from_numpy(raw[:, 8:10].astype(np.float32))

    torch.manual_seed(7)
    preds = targets + 0.1 * torch.randn_like(targets)

    # --- independent slow reference, written separately from run/metrics.py ---
    inputs64 = inputs.double().numpy()
    targets64 = targets.double().numpy()
    preds64 = preds.double().numpy()

    within = 0
    considered = 0
    sign_correct = 0
    sign_total = 0

    for i in range(len(raw)):
        # Layout: a = cols 0-1, op one-hot = 2-5, b = cols 6-7, target = 8-9.
        a_sign, a_log = inputs64[i, 0], inputs64[i, 1]
        b_sign, b_log = inputs64[i, 6], inputs64[i, 7]
        op = int(np.argmax(inputs64[i, 2:6]))

        # Encoding is [sign, log10|value|] with sign 1 => positive, 0 =>
        # negative. There is no is_zero token: a log at or below LOG10_MIN
        # decodes to zero, and zero is outside the domain.
        def _dec(sign, log):
            if log <= ILOG10_MIN:
                return 0.0
            return (1.0 if round(sign) == 1 else -1.0) * 10 ** log

        a = _dec(a_sign, a_log)
        b = _dec(b_sign, b_log)

        if op == 0:
            true = a + b
        elif op == 1:
            true = a - b
        elif op == 2:
            true = a * b
        else:
            true = a / b if b != 0 else float("nan")

        # decoded prediction, matching the sign-binarisation the metric uses
        # Prediction decode mirrors run/metrics.py exactly: the sign is
        # binarised at 0/1 (not clamped) so a head at -0.9995 still counts as
        # negative.
        p_sign = round(preds64[i, 0])
        p_log = preds64[i, 1]
        magnitude = (1.0 if p_sign == 1 else -1.0) * 10**p_log
        pred = 0.0 if p_log <= ILOG10_MIN else magnitude

        t_sign = round(targets64[i, 0])
        if targets64[i, 1] <= ILOG10_MIN:
            pass
        else:
            sign_total += 1
            pred_sign_r = round(preds64[i, 0])
            if pred_sign_r == t_sign:
                sign_correct += 1

        if true == 0 or not np.isfinite(true):
            continue
        considered += 1
        if abs(pred - true) / abs(true) < 0.05:
            within += 1

    assert considered > 0, "no non-zero targets in reference slice"
    ref_within5 = within / considered
    ref_sign_acc = sign_correct / sign_total if sign_total else float("nan")

    new_m, _ = MET.compute_metrics(inputs, preds, targets)
    print(
        f"[test_metric_port] within5 slow={ref_within5:.6f} "
        f"vec={new_m['within5']:.6f}  "
        f"sign slow={ref_sign_acc:.6f} vec={new_m['sign_accuracy']:.6f}"
    )
    # Counts must agree exactly, not just approximately.
    vec_count = round(new_m["within5"] * considered)
    assert abs(vec_count - within) <= 1, (
        f"within5 hit count differs: slow={within} vec={vec_count}"
    )
    assert abs(ref_within5 - new_m["within5"]) < 1e-7, (
        f"within5 mismatch: slow={ref_within5} vec={new_m['within5']}"
    )
    assert abs(ref_sign_acc - new_m["sign_accuracy"]) < 1e-7, (
        f"sign_accuracy mismatch: slow={ref_sign_acc} "
        f"vec={new_m['sign_accuracy']}"
    )
    print("[test_metric_port] OK")


if __name__ == "__main__":
    test_buffers_and_pool()
    test_ks()
    test_schema()
    test_reference_paths()
    test_cache_key_covers_reference_files()
    test_metric_port()
    print("[test_data] all OK")
