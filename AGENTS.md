# AGENTS.md — How to work in this directory

Read `PROJECT.md` first for what the project is. This file is about **how to behave** here. It applies to any AI (planner, executor, reviewer).

## 0. Who you are working with
The user is a student building their first ML project. They decide scope and spend. They want honest, evidence-based answers over confident ones, and they pay for GPU time out of pocket (~$5 budget for v2). Explain reasoning briefly; don't assume ML jargon is known, but don't over-explain either.

## 1. Roles
- **Planner AI:** designs experiments and writes specs. Does not run or edit code unless asked.
- **Executor AI:** implements the spec in code, runs tests, reports results.
- **Reviewer AI:** reads code and data independently and tries to refute claims.
If your role isn't stated, ask once, or default to executor and say so.

## 2. Hard rules (do not break without explicit user approval)
1. **Never modify v1 files:** `dataset_gen.py`, `tokenizer.py`, `model.py`, `evaluate.py`, `helpers.py`, old `harness.py`, `train_fixed.csv`, `test_fixed.csv`, `sweep_results.csv`. They are the reference frame. v2 code lives in `v2_*.py`.
2. **Never delete or rewrite `shards/`, `done.jsonl`, `models/`, `merged_*.csv`, or `failures.log`.** They are paid-for results. If a rerun is needed, bump `HARNESS_VERSION` (new job IDs) instead of deleting.
3. **fp32 only.** `allow_tf32=False`, `set_float32_matmul_precision("highest")`. No AMP/bf16/fp16.
4. **Never drop diverged runs.** Keep them with `diverged=1`, within5=0. Don't filter them out of recipe selection or analysis unless you penalize them explicitly.
5. **Don't couple seeds.** No global grad clipping, no shared parameters across the seed axis.
6. **Don't change the metric definition** (`within5`, relative error in float64 against truth recomputed from decoded inputs, zero-truth rows excluded) without telling the user; it would break comparison with v1.
7. **No per-step `.item()`/`.any()`/`.cpu()` in the training loop.** Check divergence every ~500 steps.
8. **Preserve crash-resume:** deterministic job IDs; the `done.jsonl` line is written last; schema-aligned appends (`v2_common.append_rows`); failures logged and skipped.
9. **Do not spend money without approval.** Don't start a long run, rent anything, or launch GPU jobs on your own. State the estimated cost first.
10. **Don't commit to the rented GPU until the gate passes** (see §4).

## 3. Honesty and evidence rules
- **Say what you actually did.** "I read the code" ≠ "I ran it". Label results as *measured*, *inferred*, or *unverified*.
- **Never invent numbers.** If a value isn't in a file or output you saw, say so. Don't fill in file contents you haven't read; open the file.
- **Treat prior claims as hypotheses.** Earlier planner claims were wrong several times (see `PROJECT.md` §2). In particular, don't cite v1 slices as proof that data size, width, or batch size "matters" — steps confound them.
- **Quantify noise before ranking.** Compare configs using multi-seed means and a noise estimate. Seed std depends on the error level (work in log-error space), so don't reuse the v1 0.016 figure at 0.99 accuracy.
- **Don't cherry-pick.** Report the actual top-N table, not a hand-picked subset. Mention winner's curse when quoting a maximum of many runs.
- **Report negative results and surprises.** If the gate fails or a phase contradicts the plan, stop and tell the user rather than patching around it.
- If you spot a bug in someone else's code (including your own earlier work), say so plainly and fix it.

## 4. Standard workflow
1. **Before coding:** read the relevant existing files; check filenames on disk (`v2_` prefix) and which modules actually exist.
2. **Run the tests first** (CPU is fine, costs nothing):
   - `python v2_test_equivalence.py`
   - `python v2_test_data.py` (buffer repetition, **KS test vs `train_fixed.csv`**, schema, metric port)
   A failed KS test means the new sampler's distribution differs from v1 (check `MAX_INPUT_EXPONENT` against `dataset_gen.py`). Stop and report.
3. **Smoke test end-to-end** on CPU or the cheapest GPU with `--steps-scale 0.01` on non-legacy phases. Confirm shards, bins, curves and `done.jsonl` all get written and `merge` produces a valid file.
4. **Gate:** run phase `0c` (legacy reproduction), `merge`, then `check-gate`. Expected (`legacy_within5`): 128³ lr1e-3 bs256 80k ≈ 0.846 ± 0.03; 128² lr3e-3 bs128 160k ≈ 0.985 ± 0.005; 512³ lr1e-3 bs256 160k ≈ 0.993 ± 0.005. If it fails, **stop**.
5. **`calibrate`**, read the printed cost estimate, and get user approval for the budget.
6. **Run in stages:** 1A–1C → `merge` → `resolve-recipe` → plan/run 2–5 → `merge` → plan/run 6 → `merge` → `analyze`. Do not plan phases 2–5 before `recipe.json` exists; do not plan phase 6 before merged results exist.
7. On a rented machine: run inside `tmux`, sync `shards/` off the box periodically, and shut the instance down when finished.

## 5. Coding conventions
- Python 3, PyTorch, pandas, numpy, scipy. Match the style of the surrounding file.
- Configs are plain dicts; **every field that changes the experiment must be in the config (and hence the job ID) and in the output schema** (`RUN_COLUMNS`). If you add a config knob (e.g. `pool_size`), add the column too.
- Everything that affects data or standardization must be reflected in cache keys (`v2_test_sets.pt`, `v2_stats_*.json`) — include a data-version hash or `HARNESS_VERSION`.
- Compute relative error and decoding in float64. Generate data in float64, encode to float32.
- Use `torch.Generator` objects that persist across draws; never re-seed inside a sampling call.
- Multiprocessing on CUDA: use the `spawn` start method; never touch CUDA in the parent before starting workers.
- Keep modules importable without side effects (no GPU work or file writes at import).
- Add a test when you fix a bug that a test could have caught.

## 6. Interpreting results (guidance for analysis)
- Always plot/tabulate within5 against **steps** and **train_flops**, not just architecture; this is the main v1 confound.
- For `+`/`−` errors, look at the **κ bins** (and `T_cancel`) before blaming data coverage. Bins with κ > ~1e4 are at the float32 noise floor.
- Phase 3 reading: if cancellation-bin error drops while uniform within5 holds → coverage problem; if it doesn't drop → conditioning/precision.
- Phase 2 reading: compare `train_within5` vs test within5 per pool size; a large gap means data-limited.
- Use Phase 6 (fresh seeds, `T_fresh`) for any claim about which config is "best"; everything earlier is for exploration.
- Pareto plots: within5 vs `train_flops` and vs `n_params`; don't use the v1 efficiency metric.

## 7. Communicating with the user
- Lead with the verdict (works / doesn't / unverified), then the evidence, then next steps.
- Give a prioritized fix list rather than a wall of nitpicks; separate **blockers** from **nice-to-haves**.
- If a request conflicts with these rules, say which rule and why, and let the user decide.
- Keep a short changelog entry (file, what, why) when you edit code, so the next AI can see what changed.

## 8. Open items to check on arrival
See `PROJECT.md` §5. Before relying on any module, confirm whether those issues are already fixed in the current files.
