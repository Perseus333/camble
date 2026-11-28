"""Post-sweep analysis. Reads merged_{runs,bins,curves}.csv.

Bugs fixed:
  * uses `steps` (was `total_steps`)
  * T_fresh table added
  * pool-vs-online compares pool_size against online, not conflated with mode
  * kappa coverage line
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
OUT = os.path.join(RESULTS_DIR, "analysis")
os.makedirs(OUT, exist_ok=True)


def _load():
    runs = pd.read_csv(os.path.join(RESULTS_DIR, "merged_runs.csv"))
    merged_bins = os.path.join(RESULTS_DIR, "merged_bins.csv")
    bins = pd.read_csv(merged_bins) if os.path.exists(merged_bins) else None
    curves = (
        pd.read_csv(os.path.join(RESULTS_DIR, "merged_curves.csv"))
        if os.path.exists(os.path.join(RESULTS_DIR, "merged_curves.csv"))
        else None
    )
    return runs, bins, curves


def _dedupe_seed_means(df):
    """Mean within5 per (config, seed)."""
    return (
        df.groupby(
            [
                "hidden_layers",
                "lr",
                "batch_size",
                "steps",
                "activation",
                "loss",
                "layer_norm",
                "p_cancel",
                "mode",
                "seed",
            ],
            dropna=False,
        )["within5"]
        .mean()
        .reset_index()
    )


def plot_within5_vs_steps(runs):
    # restrict to phase 1a/1c — the collapse plots
    d = runs[runs["phase"].isin(["1a", "1c"])]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for w, grp in d.groupby("hidden_layers"):
        g = grp.groupby("steps")["within5"].agg(["mean", "std"]).reset_index()
        ax[0].errorbar(
            g["steps"], g["mean"], yerr=g["std"], label=w, marker="o", capsize=2
        )
    ax[0].set_xscale("log")
    ax[0].set_xlabel("steps")
    ax[0].set_ylabel("within5")
    ax[0].set_title("within5 vs steps (by width, phases 1a+1c)")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3)

    for lr, grp in d.groupby("lr"):
        g = grp.groupby("steps")["within5"].agg(["mean", "std"]).reset_index()
        ax[1].errorbar(
            g["steps"], g["mean"], yerr=g["std"], label=f"{lr:g}", marker="o", capsize=2
        )
    ax[1].set_xscale("log")
    ax[1].set_xlabel("steps")
    ax[1].set_ylabel("within5")
    ax[1].set_title("within5 vs steps (by LR)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/within5_vs_steps.png", dpi=140)
    plt.close(fig)


def plot_best_lr(runs):
    d = runs[runs["phase"].isin(["1a", "1b", "1c"])]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1C: best LR per arch
    ic = d[d["phase"] == "1c"]
    if not ic.empty:
        agg = ic.groupby(["hidden_layers", "lr"])["within5"].mean().reset_index()
        idx = agg.groupby("hidden_layers")["within5"].idxmax()
        bw = agg.loc[idx]
        wvals = bw["hidden_layers"].str.split("x").str[0].astype(int)
        dv = bw["hidden_layers"].str.count("x") + 1
        for depth in sorted(dv.unique()):
            sub = bw[dv == depth]
            ax[0].plot(
                sub["hidden_layers"].str.split("x").str[0].astype(int),
                sub["lr"],
                "o-",
                label=f"depth {depth}",
            )
        ax[0].set_xscale("log")
        ax[0].set_yscale("log")
        ax[0].set_xlabel("width")
        ax[0].set_ylabel("best LR")
        ax[0].set_title("best LR vs width (1C)")
        ax[0].legend(fontsize=7)
        ax[0].grid(alpha=0.3)

    # 1A: LR × steps, best-per-step
    ia = d[d["phase"] == "1a"]
    if not ia.empty:
        agg = ia.groupby(["steps", "lr"])["within5"].mean().reset_index()
        idx = agg.groupby("steps")["within5"].idxmax()
        b = agg.loc[idx].sort_values("steps")
        ax[1].plot(b["steps"], b["lr"], "o-")
        ax[1].set_xscale("log")
        ax[1].set_yscale("log")
        ax[1].set_xlabel("steps")
        ax[1].set_ylabel("best LR")
        ax[1].set_title("best LR vs steps (1A)")
        ax[1].grid(alpha=0.3)

    # 1B: best LR vs bs
    ib = d[d["phase"] == "1b"]
    if not ib.empty:
        agg = ib.groupby(["batch_size", "lr"])["within5"].mean().reset_index()
        idx = agg.groupby("batch_size")["within5"].idxmax()
        b = agg.loc[idx].sort_values("batch_size")
        ax[2].plot(b["batch_size"], b["lr"], "o-")
        ax[2].set_xscale("log")
        ax[2].set_yscale("log")
        ax[2].set_xlabel("batch size")
        ax[2].set_ylabel("best LR")
        ax[2].set_title("best LR vs batch size (1B)")
        ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"{OUT}/best_lr.png", dpi=140)
    plt.close(fig)


def plot_pareto(runs, x_col):
    agg = (
        runs.groupby(["hidden_layers", "lr", "batch_size", "steps"])
        .agg(within5=("within5", "mean"), x=(x_col, "first"))
        .reset_index()
        .sort_values("x")
    )
    best, frontier = -1, []
    for _, r in agg.iterrows():
        if r["within5"] > best:
            best = r["within5"]
            frontier.append(r)
    fr = pd.DataFrame(frontier)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(agg["x"], agg["within5"], alpha=0.25, s=10, label="all")
    ax.plot(fr["x"], fr["within5"], "r-o", label="Pareto")
    ax.set_xscale("log")
    ax.set_xlabel(x_col)
    ax.set_ylabel("within5")
    ax.set_title(f"Pareto: within5 vs {x_col}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/pareto_{x_col}.png", dpi=140)
    plt.close(fig)


def kappa_table(bins):
    if bins is None:
        return "bins.csv missing"
    k = bins[(bins["family"] == "kappa") & (bins["testset"] == "T_main")]
    if k.empty:
        return "no T_main kappa bins"
    return (
        k.groupby(["hidden_layers", "bin"])
        .agg(
            within5=("within5", "mean"), err_share=("err_share", "mean"), n=("n", "sum")
        )
        .reset_index()
        .to_string(index=False)
    )


def seed_noise(runs):
    g = (
        runs.groupby(["hidden_layers", "lr", "batch_size", "steps"])
        .agg(w5_mean=("within5", "mean"), w5_std=("within5", "std"))
        .dropna()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(1 - g["w5_mean"], g["w5_std"], s=12, alpha=0.6)
    ax.set_xlabel("1 - within5")
    ax.set_ylabel("seed std of within5")
    ax.set_title("seed noise vs error rate")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/seed_noise.png", dpi=140)
    plt.close(fig)
    return g.describe().to_string()


def finite_pool_plot(runs):
    d = runs[runs["phase"] == "2"]
    if d.empty:
        return "no phase-2 runs"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode, grp in d.groupby("mode"):
        if mode == "online":
            agg = (
                grp.groupby("hidden_layers")["within5"]
                .agg(["mean", "std"])
                .reset_index()
            )
            ax.errorbar(
                agg["hidden_layers"],
                agg["mean"],
                yerr=agg["std"],
                marker="o",
                label="online",
            )
        else:
            agg = (
                grp.groupby(["hidden_layers", "pool_size"])["within5"]
                .agg(["mean", "std"])
                .reset_index()
            )
            for hl, sub in agg.groupby("hidden_layers"):
                ax.errorbar(
                    sub["pool_size"],
                    sub["mean"],
                    yerr=sub["std"],
                    marker="s",
                    label=f"{mode} {hl}",
                )
    ax.set_xscale("log")
    ax.set_ylabel("within5")
    ax.set_title("phase 2: pool vs online")
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/finite_pool.png", dpi=140)
    plt.close(fig)

    # Also compare train_within5 vs within5 for pool runs
    pool = d[d["mode"] == "pool"]
    if not pool.empty:
        gap = (
            pool.groupby(["hidden_layers", "pool_size"])
            .agg(test=("within5", "mean"), train=("train_within5", "mean"))
            .reset_index()
        )
        gap["gap"] = gap["test"] - gap["train"]
        return gap.to_string(index=False)
    return "no pool runs"


def phase3_plot(runs):
    d = runs[runs["phase"] == "3"]
    if d.empty:
        return "no phase-3 runs"
    agg = (
        d.groupby("p_cancel")
        .agg(
            uniform=("within5", "mean"),
            uniform_std=("within5", "std"),
            cancel=("cancel_within5", "mean"),
            cancel_std=("cancel_within5", "std"),
        )
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(
        agg["p_cancel"],
        agg["uniform"],
        yerr=agg["uniform_std"],
        label="uniform (T_main)",
        marker="o",
    )
    ax.errorbar(
        agg["p_cancel"],
        agg["cancel"],
        yerr=agg["cancel_std"],
        label="cancellation (T_cancel)",
        marker="s",
    )
    ax.set_xlabel("p_cancel")
    ax.set_ylabel("within5")
    ax.set_title("phase 3: sampler comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase3_sampler.png", dpi=140)
    plt.close(fig)
    return agg.to_string(index=False)


def phase6_table(runs):
    d = runs[runs["phase"].astype(str).str.startswith("6")]
    if d.empty:
        return "no phase-6 runs"
    agg = (
        d.groupby(["hidden_layers", "lr", "batch_size", "steps", "phase"])
        .agg(
            within5_mean=("within5", "mean"),
            within5_std=("within5", "std"),
            fresh_within5_mean=("fresh_within5", "mean"),
            fresh_within5_std=("fresh_within5", "std"),
            n=("within5", "count"),
        )
        .reset_index()
    )
    return agg.to_string(index=False)


def kappa_coverage_report():
    path_candidates = [
        p
        for p in os.listdir(".")
        if p.startswith("cache_") and p.endswith("_test_sets.pt")
    ]
    if not path_candidates:
        return "no test-sets cache found"
    import torch

    obj = torch.load(path_candidates[0], map_location="cpu")
    cov = obj.get("kappa_coverage_T_main")
    if not cov:
        return "no coverage recorded"
    return (
        f"T_main: n_addsub={cov['n_addsub']}, "
        f"frac kappa>1e4 = {cov['gt_1e4']:.3%}, "
        f"frac kappa>1e5 = {cov['gt_1e5']:.3%}"
    )


def main():
    runs, bins, curves = _load()
    summary = []

    plot_within5_vs_steps(runs)
    plot_best_lr(runs)
    plot_pareto(runs, "train_flops")
    plot_pareto(runs, "n_params")

    summary.append("=== kappa coverage (T_main) ===")
    summary.append(kappa_coverage_report())

    summary.append("\n=== kappa bins on T_main ===")
    summary.append(kappa_table(bins))

    summary.append("\n=== seed std ===")
    summary.append(seed_noise(runs))

    summary.append("\n=== phase 2: pool vs online ===")
    summary.append(finite_pool_plot(runs))

    summary.append("\n=== phase 3: sampler comparison ===")
    summary.append(phase3_plot(runs))

    summary.append("\n=== phase 6 (T_main + T_fresh) ===")
    summary.append(phase6_table(runs))

    with open(f"{OUT}/summary.txt", "w") as f:
        f.write("\n".join(str(s) for s in summary))
    print(f"[analyze] wrote {OUT}/summary.txt + PNGs")


if __name__ == "__main__":
    main()
