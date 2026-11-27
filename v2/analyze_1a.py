"""Analyze phase 1A alone, from merged_runs.csv (or the raw shards).

Phase 1A question: does accuracy collapse onto a single steps curve across LRs?

Run:  python analyze_1a.py
"""

import sys

import numpy as np
import pandas as pd

PHASE = "1a"


def load(phase=PHASE):
    try:
        runs = pd.read_csv("merged_runs.csv")
    except FileNotFoundError:
        sys.exit("merged_runs.csv not found — run `python harness.py merge` first")
    d = runs[runs["phase"] == phase].copy()
    if d.empty:
        sys.exit(f"no rows for phase {phase}")
    # aggregate the 4 seeds per config
    g = (
        d.groupby(["hidden_layers", "lr", "batch_size", "steps"])["within5"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    g["sem"] = g["std"] / np.sqrt(g["count"])
    return d, g


def main():
    raw, g = load()
    print(f"phase {PHASE}: {len(raw)} seed-rows, {len(g)} configs, "
          f"steps {sorted(g.steps.unique())}")
    print(f"diverged rows: {int(raw.diverged.sum())} of {len(raw)}")
    print()

    piv = g.pivot_table(index="steps", columns="lr", values="mean")
    print("=== within5 by steps (rows) x LR (cols) ===")
    print(piv.round(3).to_string())
    print()

    print("=== best LR at each step count ===")
    for st in sorted(g.steps.unique()):
        sub = g[g.steps == st].sort_values("mean", ascending=False)
        top = sub.iloc[0]
        bot = sub.iloc[-1]
        # NB: use ["sem"], not .sem — the latter resolves to Series.sem()
        print(f"  steps={st:7d}: best lr={top.lr:<7} within5={top['mean']:.3f} "
              f"(±{top['sem']:.3f})  |  worst lr={bot.lr:<7} {bot['mean']:.3f}")
    print()

    print("=== is seed noise swamping LR differences? ===")
    print("  per-config seed std (mean across configs): "
          f"{g['std'].mean():.4f}   max: {g['std'].max():.4f}")
    for st in sorted(g.steps.unique()):
        sub = g[g.steps == st]
        spread = sub["mean"].max() - sub["mean"].min()
        med_sem = sub["sem"].median()
        verdict = "REAL" if spread > 2 * med_sem else "within noise"
        print(f"  steps={st:7d}: LR spread {spread:.3f} vs median SEM {med_sem:.3f} "
              f"-> {verdict}")

    # collapse test: at each LR, does within5 align on steps?
    print()
    print("=== collapse onto steps? (std across LRs at each step count) ===")
    print("  small std => LRs agree, accuracy is a function of steps alone")
    for st in sorted(g.steps.unique()):
        sub = g[g.steps == st]
        print(f"  steps={st:7d}: mean={sub['mean'].mean():.3f}  "
              f"std-across-LR={sub['mean'].std():.3f}  "
              f"range=[{sub['mean'].min():.3f}, {sub['mean'].max():.3f}]")


if __name__ == "__main__":
    main()
