"""Fixed schemas and safe CSV appending shared by harness and tests."""

import hashlib
import os

import numpy as np
import pandas as pd

import data as D

RUN_COLUMNS = [
    "config_hash",
    "phase",
    "mode",
    "hidden_layers",
    "n_params",
    "steps",
    "batch_size",
    "samples_seen",
    "train_flops",
    "wall_train_s",
    "steps_per_s",
    "final_loss",
    "lr",
    "activation",
    "loss",
    "layer_norm",
    "p_cancel",
    "pool_size",
    "dataset_size",
    "n_seeds",
    "seed_list",
    "seed",
    "diverged",
    "n_nonzero",
    "within0_5",
    "within1",
    "within2",
    "within5",
    "within10",
    "p50",
    "p90",
    "p99",
    "p99_9",
    "mean_log_err",
    "sign_accuracy",
    "zero_targets",
    "zero_hits",
    "op_+_within5",
    "op_-_within5",
    "op_*_within5",
    "op_/_within5",
    "op_+_within1",
    "op_-_within1",
    "op_*_within1",
    "op_/_within1",
    "coef_+_int",
    "coef_+_a",
    "coef_+_b",
    "coef_-_int",
    "coef_-_a",
    "coef_-_b",
    "coef_*_int",
    "coef_*_a",
    "coef_*_b",
    "coef_/_int",
    "coef_/_a",
    "coef_/_b",
    "legacy_within5",
    "legacy_within1",
    "legacy_n_nonzero",
    "cancel_within5",
    "cancel_within1",
    "fresh_within5",
    "fresh_within1",
    "fresh_n_nonzero",
    "fresh_op_+_within5",
    "fresh_op_-_within5",
    "fresh_op_*_within5",
    "fresh_op_/_within5",
    "train_within5",
]

BIN_COLUMNS = [
    "run_id",
    "phase",
    "hidden_layers",
    "seed",
    "testset",
    "family",
    "bin",
    "n",
    "within5",
    "within1",
    "err_share",
]

CURVE_COLUMNS = ["run_id", "phase", "hidden_layers", "step", "ema_loss", "test_within5"]


def _needs_header(path):
    return not os.path.exists(path) or os.path.getsize(path) == 0


def append_rows(path, rows, columns):
    """Append rows to a CSV, aligning to `columns`. Missing fields → NaN.
    Writes header only if the file is new/empty. Fixes mixed-schema corruption
    and mid-file header rows."""
    if not rows:
        return
    header = _needs_header(path)
    frame = pd.DataFrame(
        [{c: r.get(c, np.nan) for c in columns} for r in rows],
        columns=columns,
    )
    frame.to_csv(path, mode="a", header=header, index=False)


# --------------------------------------------------------------------------
# Cache-key helpers (fix for stale-cache bug)
# --------------------------------------------------------------------------


def _file_fingerprint(path):
    """Size + mtime + leading content hash of a reference CSV.

    The reference CSVs are inputs to T_legacy and to the legacy/online stats
    caches, so which file (and which revision of it) was used must be part of
    the cache key. Without this, swapping in a different test_fixed.csv leaves
    the key unchanged and the stale cache is silently reused.
    """
    try:
        st = os.stat(path)
    except OSError:
        return f"{os.path.basename(path)}:missing"
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))  # 1 MiB is plenty to distinguish revisions
    return f"{os.path.basename(path)}:{st.st_size}:{int(st.st_mtime)}:{h.hexdigest()[:8]}"


# Repo root is the parent of run/ ; reference data lives in data/.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_REPO_ROOT, "data")
RESULTS_DIR = os.path.join(_REPO_ROOT, "results")

# Reference data files that must be reflected in every cache key.
REFERENCE_FILES = (
    os.path.join(DATA_DIR, "train_fixed.csv"),
    os.path.join(DATA_DIR, "test_fixed.csv"),
)


def data_signature():
    """Hash of every data constant AND reference file that invalidates caches."""
    payload = (
        f"{D.MAX_INPUT_EXPONENT}|{D.INPUT_SIZE}|{D.OUTPUT_SIZE}|"
        f"{D.MIN_ABS_RESULT}|{D.MAX_ABS_RESULT}|{D.CANCEL_LOG_KAPPA_MAX}|"
        f"{D.TOKENS_PER_NUM}|"
        + "|".join(_file_fingerprint(p) for p in REFERENCE_FILES)
    )
    return hashlib.md5(payload.encode()).hexdigest()[:8]


def cache_path(name, version):
    return f"cache_{version}_{data_signature()}_{name}"
