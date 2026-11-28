# AGENTS.md

Read `README.md` first. This file is how to work here.

## The one rule

**Leave the repo no messier than you found it.** It was cleaned up twice because
half-finished code accumulated. Before adding a file, ask whether the repo is
genuinely better with it in.

- Root holds only `README.md`, `AGENTS.md`, `.gitignore`, and the four
  directories. New root entries need approval.
- Justify every new file in one sentence. "Might be useful later" is not one.
  Scratch work goes in `data/`.
- Never duplicate a module. Never leave a bare relative path — anchor at
  `REPO_ROOT`. A bare name once built the legacy test set from a stale
  1,000-row copy while the gate compared against the 20,000-row reference.

## Hard rules

1. `results/` holds summaries and analysis. Never rewrite or delete them.
1. fp32 only: `allow_tf32=False`, `set_float32_matmul_precision("highest")`.
1. Preserve crash-resume: deterministic job IDs, `done.jsonl` last, schema-aligned
   appends, failures logged and skipped.
1. No per-step `.item()`/`.any()`/`.cpu()` in a training loop.
1. Don't change the `within5` definition without saying so.

## Workflow

1. Read the file before editing it.
1. `python tests/run_tests.py` must be green before claiming success.
1. Smoke-test training/sweep changes on CPU with a tiny step count.
1. Get approval before any GPU run.

