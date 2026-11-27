"""Three tests that would have caught the blockers.

test_buffers_and_pool — consecutive online buffers differ; 640k pool has
                        no duplicate rows.
test_ks              — two-sample KS of the online sampler vs train_fixed.csv
                        on all 13 columns.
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

# The reference CSVs live at the repository root (train_fixed.csv / test_fixed.csv),
# NOT next to this file. An earlier revision shipped stale truncated copies inside
# `v2/` (5k/1k rows, generated at MAX_EXPONENT=5 => inputs +-4 decades), and the bare
# relative defaults silently picked those up, making the KS test fail against the
# wrong distribution. Anchor every reference path at the repo root explicitly.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_TRAIN_CSV = os.path.join(REPO_ROOT, "train_fixed.csv")
REF_TEST_CSV = os.path.join(REPO_ROOT, "test_fixed.csv")

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

import common as C
import data as D
import metrics as MET
import training as T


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
    print(f"  z_ref={report['z_ref']}  z_fresh={report['z_fresh']}")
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
    """Regression: reference CSVs must resolve to the repo root, not to stale
    truncated copies inside v2/.

    This is the bug that made the KS test fail and built T_legacy from a
    1k-row/+-4-decade file while check-gate compared against v1 numbers
    measured on the real 20k/+-5 set.
    """
    import pandas as pd

    import harness as H

    # 1. Paths must be absolute and point at the repo root.
    for name, path in (("T_LEGACY_CSV", H.T_LEGACY_CSV),
                       ("TRAIN_LEGACY_CSV", H.TRAIN_LEGACY_CSV)):
        assert os.path.isabs(path), f"{name} is not absolute: {path}"
        assert os.path.dirname(path) == REPO_ROOT, (
            f"{name} does not live at the repo root: {path}"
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
        import harness as H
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
    import harness as H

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
    csv_path = csv_path or REF_TEST_CSV
    if not os.path.exists(csv_path):
        print(f"[test_metric_port] skip — {csv_path} not present")
        return
    try:
        # The legacy v1 modules live at the repo root and are NOT importable by
        # name from here: `model` exists in both v2/ and the repo root with
        # different APIs, and sys.path[0] is the CWD (''), so a plain
        # `import model` silently picks up v2/model.py. Load the legacy files by
        # explicit path to sidestep the collision entirely.
        import importlib.util

        def _load_from_root(mod_name, filename):
            path = os.path.join(REPO_ROOT, filename)
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            # register before exec: the legacy modules import each other by name
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod

        # helpers/tokenizer must be registered before evaluate/model are executed,
        # because evaluate.py does `import helpers` / `import tokenizer` by name.
        sys.modules.setdefault("helpers", _load_from_root("helpers", "helpers.py"))
        if "tokenizer" not in sys.modules:
            _load_from_root("tokenizer", "tokenizer.py")

        old_evaluate = _load_from_root("v1_evaluate", "evaluate.py")
        old_model = _load_from_root("v1_model", "model.py")
        from torch.utils.data import Subset
    except Exception as e:
        print(f"[test_metric_port] skip — old modules not importable ({e})")
        return

    old_ds = old_model.ArithmeticDataset(csv_path, 10, 3)
    n = min(n, len(old_ds))

    # Robust access: fall back to CSV if the old dataset doesn't expose .inputs
    if hasattr(old_ds, "inputs") and hasattr(old_ds, "outputs"):
        inputs = old_ds.inputs[:n]
        targets = old_ds.outputs[:n]
    else:
        import pandas as pd

        raw = pd.read_csv(csv_path, header=None).values.astype(np.float32)
        inputs = torch.from_numpy(raw[:n, :10])
        targets = torch.from_numpy(raw[:n, 10:13])

    sub = Subset(old_ds, range(n))
    torch.manual_seed(7)
    preds = targets + 0.1 * torch.randn_like(targets)

    old_m = old_evaluate.compute_metrics(sub, preds, targets)
    new_m, _ = MET.compute_metrics(inputs, preds, targets)

    for key in ("within5", "sign_accuracy"):
        a, b = old_m[key], new_m[key]
        assert abs(a - b) < 1e-6, f"{key}: old={a} new={b}"
    print(
        f"[test_metric_port] OK (within5 old={old_m['within5']:.6f} "
        f"new={new_m['within5']:.6f})"
    )


if __name__ == "__main__":
    test_buffers_and_pool()
    test_ks()
    test_schema()
    test_reference_paths()
    test_cache_key_covers_reference_files()
    test_metric_port()
    print("[test_data] all OK")
