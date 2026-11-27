# v2 Changelog

Format: file — what changed — why. Newest first.

---

## 2026-11-15 — Test-harness pass (no training runs)

Session goal: fix issues surfacing during testing. All changes verified by
`python test_data.py` and `python test_equivalence.py` (both green) plus a
12-second end-to-end smoke run. **No GPU was used and no money was spent.**

### Root problem

`v2/` contained **stale truncated copies of the reference CSVs**
(`v2/train_fixed.csv`: 5,000 rows; `v2/test_fixed.csv`: 1,000 rows) generated at
`MAX_EXPONENT=5`, i.e. inputs spanning ±4 decades. The real references at the
repo root are 160,000 / 20,000 rows and span **±5 decades**.

Crucially, these stale copies are **not prefixes** of the root files — they are
output from an older generator run. Because several modules used bare relative
filenames, running from `v2/` silently picked up the wrong files.

Two consequences, one of which corrupted a gate metric:

1. `test_ks` failed on columns 2, 9, 12 (KS p ≈ 1e-42) — it was comparing the
   sampler against the stale ±4 copy.
2. **`T_legacy` was built from the 1,000-row ±4 copy**, so `legacy_within5` —
   the metric `check-gate` relies on — was being measured against the wrong
   distribution. `check-gate` compares against v1 numbers measured on the real
   20,000-row ±5 set, so the gate could have passed or failed spuriously.

### Changes

- **`data.py`** — `_sample_magnitudes` resolved its range from **default
  arguments** (`lo=INPUT_LO, hi=INPUT_HI`), freezing them at import. Rebinding
  the module constants silently did nothing (this made a verification attempt
  give a wrong answer). Now resolves `lo`/`hi` at call time. Also replaced the
  misleading `MAX_INPUT_EXPONENT = 5  # = original MAX_EXPONENT(6) - 1` comment:
  the value 5 is the *input* exponent, the `-1` already applied. Verified
  against the root CSVs. **The value itself was already correct — no change.**

- **`harness.py`** — `T_LEGACY_CSV` / `TRAIN_LEGACY_CSV` were bare relative
  names resolving against the CWD. Now anchored at the repo root via
  `REPO_ROOT`, so `T_legacy` is always built from the real `test_fixed.csv`.

- **`common.py`** — `data_signature()` hashed only data constants, so swapping a
  reference CSV left the cache key unchanged and the stale cache was reused
  silently. It now also hashes size + mtime + 1 MiB content of both reference
  CSVs (new `_file_fingerprint`, `REFERENCE_FILES`). Signature changed
  `2a698b36` → `ea2a4563`, which correctly invalidated the poisoned cache.

- **`dataset_gen.py`** (the `v2/` copy) — was `MAX_EXPONENT = 5` while the root
  original is `6`; it differed from v1 in exactly that one line and is imported
  by nothing in `v2/`. Restored to `6` with a comment explaining the trap. This
  is the most likely origin of the stale ±4 CSVs.

- **`test_data.py`** —
  - Reference paths anchored at `REPO_ROOT` (`REF_TRAIN_CSV`, `REF_TEST_CSV`);
    `test_ks` / `test_metric_port` default to them.
  - `test_metric_port` was **silently skipping** (bare `import model` resolved to
    `v2/model.py`, a different API, and `helpers` was not importable). It now
    loads the legacy modules by explicit file path, sidestepping the `model`
    name collision between `v2/` and the repo root. It genuinely runs and
    confirms `within5` agreement: old `0.171000`, new `0.171000`.
  - **New `test_reference_paths`** — asserts the harness paths are absolute and
    at the repo root, that the files have the reference row counts
    (20,000 / 160,000), and that any cached `T_legacy` has the same row count as
    the current reference file.
  - **New `test_cache_key_covers_reference_files`** — asserts every reference
    file contributes to the cache key and that the cache path embeds the
    signature.

### Verification (all measured, CPU)

| Check | Result |
|---|---|
| `test_equivalence.py` | PASS — max seed-0 Δ output 1.863e-08 |
| `test_data.py` (6 tests) | PASS, no skips |
| KS vs root `train_fixed.csv` | PASS, 0 bad columns (was 3) |
| `test_metric_port` | old 0.171000 = new 0.171000 |
| Smoked `T_legacy` | 20,000 rows, ±5, **bit-identical** to root `test_fixed.csv` |
| End-to-end smoke (60 steps, S=1) | 12.5 s; shards/bins/curves/`done.jsonl` written |
| `merge` | valid; dedupe on `(config_hash, seed)` works |
| Crash-resume | re-run reported "0 jobs to run", no duplicate rows |

Smoke artifacts were removed afterwards so `merged_runs.csv` is clean for real
runs. The rebuilt `cache_*_test_sets.pt` was **kept** (it costs ~20 min of CPU to
regenerate).

### Measured CPU throughput (for future cost estimates)

~**5 steps/s** for 128³, S=1, batch 256 (≈200 ms/step). Phase 0c on this laptop
would be many hours, dominated by the 512³ job — confirming the gate needs the
rented GPU.

### PROJECT.md §5 open items — status re-checked on disk

Items **1–10 are all already fixed** in the current code (verified by reading,
not assumed). Item 11 (`MAX_INPUT_EXPONENT`) was the only genuinely open one and
is now resolved: **the sampler is correct**, the stale CSVs were wrong.

Remaining known gaps (unchanged by this pass, not blockers):
- `analyze.py` still needs a real end-to-end run against merged results to be
  trusted; it has never been exercised on real data.
- `calibrate` / `check-gate` have not been run (would need training; deferred at
  user's request).
- The stale `v2/train_fixed.csv` and `v2/test_fixed.csv` are still on disk. They
  are now unreachable from any code path (all references are root-anchored) and
  the user confirmed they are regenerable; left in place rather than deleted.
