# Epic Calculator — Project Overview (for AI agents)

Read this first. Then read `AGENTS.md` for how to work in this directory.
Status of this document: written after the v2 harness's second review round. Anything marked **UNVERIFIED** has not been run or confirmed.

---

## 1. What the project is

**Epic Calculator** is a small neural network (an MLP) that *approximates* arithmetic (`+ − × ÷`) on pairs of real numbers instead of computing it exactly. It is the user's first ML project, built top-down (learning by building, not coursework). PyTorch.

**Task:** given `(a, op, b)`, predict the result. Operands are sampled log-uniformly over many orders of magnitude; results can be very large or very small.

**Number encoding.** Every number (inputs and output) is a triple `[sign, is_zero, log10|value|]`.
- Input vector: 10 values = `a`(3) + one-hot operator(4) + `b`(3). Column layout: `a` = cols 0–2, op = 3–6, `b` = 7–9.
- Output vector: 3 values (the result triple). Train CSV rows are 13 columns: 10 inputs + 3 targets (target is_zero = col 11).
- Only the log-magnitude columns are standardized (mean/std from training data); sign and is_zero flags are left raw.
- Operator order is whatever `tokenizer.OPERATORS` / `OPERATOR_SYMBOLS` say; code assumes `+`=0, `−`=1, `×`=2, `÷`=3.

**Model.** Plain ReLU MLP, `nn.Linear` default init (U(±1/√fan_in)). **Loss:** plain MSE on the 3 outputs (no cross-entropy for flags — deliberate, to isolate changes). **Optimizer:** Adam, cosine LR decay to 1e-5.

**Target metric: `within5`** = fraction of test rows with relative error `|pred − true| / |true| < 5%`. Rows whose true result is exactly zero are excluded from relative-error metrics. "Truth" for the metric is recomputed in float64 from the decoded (float32-rounded) inputs.

**Known representability limit.** Inputs are float32 log-encoded (~1e-6 relative precision). For effective subtraction with condition number κ = (|a|+|b|)/|a−b| above ~1e4, the inputs no longer determine the result to 5%. Bins above that measure rounding, not model quality.

---

## 2. History

### v1 sweep (CPU, ~143 configs, finishing at ~test 138 / 15 h)
Random search plus one-factor-at-a-time slices over depth, width, LR, batch size, dataset size. Fixed 160k-row train set (subsampled), fixed 20k test set (`test_fixed.csv`), 50 epochs, cosine per **epoch**. Only one config had 3 seeds (128³, lr 1e-3, bs 256, 80k → 0.828 / 0.850 / 0.859, std ≈ 0.016).

Selected v1 numbers (within5, mostly seed 42):
- Data size (128³, lr 1e-3, bs256): 10k→0.349, 25k→0.565, 50k→0.713, 80k→~0.846, 160k→0.938
- LR (80k): 3e-4→0.604, 1e-3→~0.846, 3e-3→0.946
- Width (depth 3, 80k): 32→0.549, 64→0.585, 128→~0.846, 192→0.937, 256→0.971, 512→0.986
- Batch (lr fixed 1e-3, 80k): 64→0.964, 128→0.920, 256→0.846, 512→0.672
- Top results: 512³ lr1e-3 bs256 160k → 0.9929; 128×128 lr3e-3 bs128 160k → 0.9851 (18k params!); 64³ lr3e-3 bs64 160k → 0.9858 (9k params).
- Per-operator (top-20 avg): `+` 0.974, `−` 0.975, `×` 0.996, `÷` 0.9996.
- Log-linear coefficient diagnostics (`log_pred ~ a·log_a + b·log_b`) saturated at ≈1.000 for × and ÷ in all good runs.

### Key interpretation (the reason v2 exists)
**The v1 sweep mostly measured optimizer steps**, not data size, capacity, or batch size as such. `steps = dataset_size / batch_size × epochs`, and the data-size slice, the batch slice, higher LR, and larger nets all fall on one rough "more progress per step" curve (e.g. 80k@bs128 and 160k@bs256 have equal steps and similar accuracy). Consequences:
- "Data size has no ceiling", "64→128 width is a capability threshold", and "batch size is/isn't an efficiency lever" were all **confounded** in v1 and should be treated as hypotheses, not facts. (64³ reaches 0.986 with the right LR/steps, so 64-wide *can* represent the task.)
- The `+`/`−` gap may be conditioning near cancellation (κ), not data coverage. Untested. The summary didn't separate same-sign addition from effective subtraction.
- v1's "efficiency" metric `within5/√(params·time)` is broken (its top-10 are 26–86 % accuracy models).
- Earlier wrong calls by the planning AI (do not repeat these patterns): blaming representation interference for a coefficient of 0.91 (it was optimization/LR), claiming width doesn't help, chasing sign errors. **Pattern-matching on one slice has repeatedly been wrong here — design experiments that separate the variables.**

---

## 3. v2 sweep design (the thing being built now)

Goal: with ~$5 of rented GPU, produce a clean, multi-seed, step-controlled picture. Hardware: mid-range GPU (3090/4090/A4000 class), ≥8 vCPUs, workers default `min(4, cores−1)`.

**Core design decisions**
1. **Online data.** The data is synthetic, so training generates fresh samples every step on-device. "Dataset size" stops being a confound. Finite pools and the legacy fixed CSV are separate modes.
2. **Batched seeds.** S independent models of the same architecture are trained in one module (`torch.baddbmm`, weights `[S,in,out]`). Loss = sum of per-seed mean losses; Adam is elementwise so seeds stay independent. **No global grad clipping** (would couple seeds). Seed 0 of an S=2 run must equal an S=1 run with the same seed.
3. **fp32 only.** No TF32, AMP or bf16 (we chase ~1e-3 relative accuracy).
4. **No DataLoader/CSV in the hot loop; no per-step `.item()` syncs.**
5. **Diverged runs are data.** Record `diverged=1`, within5=0, keep the row. Never drop them from analysis.
6. **Cost axis = `train_flops = 6 · n_params · steps · batch`**, plus `n_params`. Wall time is secondary (tiny nets are launch-bound and noisy).
7. **LR schedule:** per-step cosine to 1e-5 with 500-step linear warmup (online/pool). `legacy` mode reproduces v1 (per-epoch cosine, no warmup).

**Data modes:** `online` (default), `pool` (fixed N rows per seed, per-epoch permutation, drop_last), `legacy` (first n rows of `train_fixed.csv`, shared across seeds).

**Test sets (fixed seeds, generated once):**
| Name | Size | Purpose |
|---|---|---|
| `T_legacy` | 20k (`test_fixed.csv`) | frame of reference vs v1 |
| `T_main` | 400k uniform | main metric |
| `T_cancel` | 200k, `+`/`−` only, effective subtraction, log10 κ ~ U(0, 3.5) | cancellation measurement (capped at 3.5 because of float32 limits) |
| `T_fresh` | 1M uniform | final winners only (avoid winner's curse) |

**Phases**
| Phase | What | Why |
|---|---|---|
| 0a–c | unit checks, calibration, legacy reproduction (gate) | prove the new engine reproduces v1 numbers before spending money |
| 1A | steps {5k…160k} × LR (6 values), 128³, bs256 | does accuracy collapse onto steps? where does optimal LR move? |
| 1B | batch {64…2048} × LR at fixed 10.24M samples seen | does batch size matter once samples & LR are controlled? |
| 1C | width {32…512} × depth {1…6} × LR, 40k steps | per-architecture tuned LR; capacity question |
| resolve | `resolve-recipe` → `recipe.json` (best LR per arch from 1C) | feeds phases 2–4 |
| 2 | pool sizes vs online (128³, 256³) | is data actually a limit? (needs `train_within5`) |
| 3 | training `p_cancel` ∈ {0, .1, .3, .6} on 256³ | coverage vs conditioning for `+`/`−` |
| 4 | silu/gelu, L1/Huber, LayerNorm × LR multiples | one-at-a-time variants |
| 5 | 64-point Sobol joint fill (S=2) | interactions the grids missed |
| 6 | Pareto-frontier candidates + 3 best at 2× steps, fresh seeds 100–107 (S=8), evaluated on `T_fresh`; plus legacy-mode variance anchors | confirmation / noise model |

Default seeds S=4 (`[42,43,44,45]`). Phase 6 seeds `[100…107]`.

**Workflow is staged** (later phases depend on earlier results): run 0c → `check-gate` → run 1A–1C → `merge` → `resolve-recipe` → plan/run 2–5 → `merge` → plan/run 6 → `merge` → `analyze`.

---

## 4. Code layout

Modules are imported as `v2_*` (e.g. `import v2_data as D`). The uploaded copies may appear without the `v2_` prefix; **use the `v2_` names on disk so the old v1 files are not overwritten** (verify the actual filenames in the directory).

| Module | Role |
|---|---|
| `v2_common.py` | fixed CSV schemas (`RUN_COLUMNS`, `BIN_COLUMNS`, `CURVE_COLUMNS`) and `append_rows` (aligns to schema, header only when file is new) |
| `v2_data.py` | vectorized sampler (float64 → encoded float32), persistent per-seed generators, pools, `generate_cancel_set`, `kappa_coverage`, standardization, `ks_test_vs_csv` |
| `v2_model.py` | `BatchedLinear`, per-seed `BatchedLayerNorm`, `BatchedMLP` |
| `v2_training.py` | `OnlineSampler`, `PoolSampler`, `LegacySampler`, LR schedule, losses, `train_batched`, `evaluate_all_seeds` |
| `v2_metrics.py` | decode, `compute_metrics`, bin tables (κ, Δlog, magnitude, operator), coefficient diagnostics |
| `v2_phases.py` | phase config builders, `resolve_recipe`, Phase 5 Sobol, Phase 6 selection |
| `v2_harness.py` | CLI: `calibrate`, `plan`, `run`, `merge`, `resolve-recipe`, `check-gate`, `analyze`; workers, job IDs, crash-resume |
| `v2_analyze.py` | plots + `summary.txt` (currently incomplete, see §5) |
| `v2_test_data.py`, `v2_test_equivalence.py` | tests (buffer repetition, KS vs `train_fixed.csv`, schema, metric port, S=1 vs S=2 equivalence) |

**v1 files (do not modify; reference only):** `dataset_gen.py`, `tokenizer.py`, `model.py` (`CalculatorMLP`, `ArithmeticDataset`, `compute_stats`), `evaluate.py`, `helpers.py`, old `harness.py`, `train_fixed.csv`, `test_fixed.csv`, `sweep_results.csv`.

**Outputs:** `shards/` (`runs_w{k}.csv`, `bins_w{k}.csv`, `curves_w{k}.csv`, `done.jsonl`), `models/{job_id}.pt`, `plan_*.json`, `merged_*.csv`, `recipe.json`, `calibration.json`, `env.json`, `failures.log`, `v2_test_sets.pt`, `v2_stats_*.json`, `analysis/`.

**Crash robustness (keep this property):** deterministic `job_id = md5(config + seeds + mode + HARNESS_VERSION)`; each worker appends to its own shard; the `done.jsonl` line is written **last**, after all outputs; re-running skips done jobs; failures go to `failures.log` and the run continues; CUDA OOM retries once with half the seeds.

---

## 5. Known status (as of the last review)

First-round bugs (repeating online buffers, pool chunks, wrong pool mode, mixed-schema CSVs, run-ID mismatch, shared LayerNorm affine, equivalence-test shape) are fixed. The second review found these **still open** unless the code already shows otherwise — check before assuming:

1. `v2_data.kappa_coverage` calls `_decode_numbers`, which no longer exists (NameError at test-set build).
2. `_write_env()` initializes CUDA in the parent, then workers are forked → crash on GPU. Use `spawn`; precompute stats caches in the parent.
3. `_init_like_linear` re-seeds a fresh generator per layer → same-shape layers get identical init. Use one generator per seed across layers.
4. `T_fresh` is never evaluated; no `fresh_*` columns.
5. `pool_size` is not recorded; `train_within5` never computed (needed for Phase 2).
6. `check-gate` compares `within5` (T_main) with v1 numbers measured on `T_legacy`; should use `legacy_within5`.
7. Phase 6 grouping ignores `p_cancel`/`mode`/`pool_size`; `resolve_recipe`/Phase 6 filter out diverged seeds (biases toward unstable LRs).
8. `v2_analyze.py` uses nonexistent `total_steps` column and mixes modes; several spec'd analyses missing.
9. Caches (`v2_test_sets.pt`, `v2_stats_*.json`) have no data-version key.
10. Per-step `valid.any()` host sync; `--steps-scale` breaks legacy runs; `merge` doesn't dedupe or glob shards; deadline guard is ineffective in the staged workflow; time estimates are crude; no CUDA-graph fallback; `--phases` ignored by `run`.
11. **UNVERIFIED:** `MAX_INPUT_EXPONENT = 5`. The original briefing said inputs span |a|,|b| ∈ [1e-8, 1e8] (`MAX_EXPONENT = 9`) with results up to 1e18. Confirm against `dataset_gen.py`; the KS test (`v2_test_data.test_ks`) must pass.

---

## 6. Glossary
- **within5 / within1:** fraction of rows with relative error < 5 % / 1 %.
- **κ (kappa):** `(|a|+|b|)/|a±b|` for the effective operation; ≈1 for same-sign addition, large near cancellation.
- **Effective subtraction:** `a+b` with opposite signs, or `a−b` with the same signs.
- **Steps:** optimizer updates. The central confound in v1.
- **OFAT:** one-factor-at-a-time slicing.
- **Pareto frontier:** configs where no cheaper config has equal or better within5.
- **Winner's curse:** the best of many noisy runs is biased upward; hence fresh seeds + `T_fresh`.
