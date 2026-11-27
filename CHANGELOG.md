# Changelog

Format: file — what changed — why. Newest first.
The v2 sweep has its own log at `v2/CHANGELOG.md`.

---

## 2026-11-16 — Drop the is_zero neuron from the production model

**Requested:** the output neurons should not include `is_zero`; change the
tokenizer if necessary.

**What changed**

| File | Change | Why |
|---|---|---|
| `tokenizer.py` | `TOKENS_PER_NUMBER` 3 → 2. Encoding is now `[sign, log10|value|]` with **sign = +1 / −1 / 0** (positive / negative / zero), replacing the old `[sign(0/1), is_zero(0/1), log10]`. | Removes the `is_zero` feature; the zero case folds into the sign neuron, so no information is lost. |
| `helpers.py` | Decode is now sign **binarisation** (not clamping); `standardize_inputs`/`standardize_targets` shifted to the 2-token column layout; added `load_csv`, `compute_stats`, `ArithmeticDataset` (moved out of `model.py`), `decode_number`, `LOG_CLIP`. | `model.py` still assumes the 11-column layout, so the production path needed its own loader. Binarising the sign matters — see the bug note below. |
| `train_production.py` | Rewritten as self-contained: input 10 → **8**, output 3 → **2**; own vectorized float64 metric; `--selftest`; `--loader-workers`; `--regenerate` auto-detects stale CSVs. | It must not change `model.py`/`evaluate.py`, which are the v1 reference frame (AGENTS.md rule 1). |
| `dataset_gen.py` | `create_dataset(..., progress=False)`; a one-line fast path for zero. | A 1M-row silent generation looked hung (~15-25 min). |
| `calculator.py` | Decodes `[sign, log10]`; `--test` now exits with a pointer to `train_production.py`. | `--test` imported `evaluate.py`, which speaks the old format. |

**Why dropping is_zero is safe (verified, not assumed)**

* `dataset_gen.create_entry` rejects any row with `|result| <= 1e-18`, so the
  target's `is_zero` was 0.0 on every row ever generated — confirmed by reading
  the full 13-column `training_data.csv` (column 11 all zeros). It was a
  constant input to the loss.
* Input `is_zero` was likewise always 0 (zero operands are rejected), so the
  old decoder's `round(is_zero) == 1` branch never fired: the saved model made
  0 exact-zero predictions on 200k test rows.
* An exact-zero result arises from cancellation (`5 - 5`), where the float32
  input logs (~1e-6 relative) do not determine the answer anyway; those rows
  were already excluded from the `within5` denominator. The other zero case is
  underflow (`0.1 * 1e-18`), where the predicted log is far below zero and
  decodes to ~0 — the right answer.

**Verification (all CPU, $0 spent)**

* `python train_production.py --selftest` — 30 checks green, including: a
  model-free oracle scores `within5 == 1.0`; a deliberate +0.05 log shift drops
  it below 0.05; the legacy 13-column CSV adapts to 10 columns **bit-for-bit**
  on all 20,000 rows of `test_fixed.csv`; LR schedule endpoints.
* The vectorized metric was checked against a **separately written slow Python
  reference** on a real trained checkpoint (40,000 rows): `within5` agreed to
  0.0e+00, mean error to 6.7e-09.
* Real training run, 8 epochs × 160k rows, 64×64×64, 3.4 min CPU: `within5`
  54.5%, `sign_accuracy` 99.99%, and the per-operator log-linear coefficients
  came out as the arithmetic signature (`×`: a=b≈+1, `÷`: a≈+1/b≈−1, `+`/`−`:
  a=b≈0.5). A 3-epoch smoke run wrote shards, logs, plots and a loadable
  checkpoint.

**Bug found and fixed while verifying:** `helpers.tokens_from_vector` only
*clamped* the sign head instead of binarising it, and `evaluate_split` built the
predicted value from the unrounded head while reporting the head itself as the
"sign". A head at −0.9995 then silently shrank every decoded magnitude by 0.05%
and made `sign_accuracy` report 93.4% for a model that classified 99.2% of
signs correctly. Fixed by binarising in one place; both the metric and
`calculator.py` now decode identically.

**Not done (needs a decision):**

* `model.py`, `evaluate.py` and `trainer.py` are untouched (AGENTS.md rule 1)
  and therefore still build 11-column `ArithmeticDataset`s / 3-output models.
  `train_production.py` no longer uses them. `harness.py` derives its sizes from
  the tokenizer, so it follows the new format, but its `sweep_results.csv` is
  historical and unchanged.
* `web/engine.js` + `web/weights.json` still hold the old 10→3 model. They are
  self-consistent, so the page still works, but they no longer match
  `calculator_model.pt`; re-exporting requires porting the JS tokenizer.
* `v2/` keeps its own 3-token tokenizer and is unaffected.
* The existing root `training_data.csv` / `testing_data.csv` are 13-column and
  will be **regenerated** on the next run (`build_data` detects the old column
  count and reports it).
