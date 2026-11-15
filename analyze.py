"""Analyze sweep_results.csv: clean, slice, plot, summarize.

Run:  python analyze_sweep.py
Outputs everything to ./analysis/
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_CSV = "sweep_results.csv"
OUTPUT_DIR = "analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------


def parse_layers(s):
    """'128x128x128' -> (128, 3). Returns (nan, nan) on parse failure."""
    try:
        parts = [int(p) for p in str(s).split("x")]
        return (parts[0], len(parts)) if parts else (np.nan, np.nan)
    except (ValueError, TypeError):
        return (np.nan, np.nan)


def load_and_clean(path):
    df = pd.read_csv(path)
    n_raw = len(df)

    parsed = df["hidden_layers"].apply(parse_layers)
    df["width"] = parsed.apply(lambda p: p[0])
    df["depth"] = parsed.apply(lambda p: p[1])

    df = df.dropna(subset=["test_within5", "width", "depth"])

    # Dedupe: identical config+seed should appear once.
    config_cols = [
        "hidden_layers",
        "lr",
        "batch_size",
        "epochs",
        "dataset_size",
        "seed",
    ]
    df = df.drop_duplicates(subset=config_cols, keep="first").reset_index(drop=True)

    # Derived quantities
    df["optimizer_steps"] = df["epochs"] * df["dataset_size"] / df["batch_size"]
    df["overfit_gap"] = df["train_within5"] - df["test_within5"]
    # Efficiency: within5 per sqrt(params * time). Higher = better Pareto.
    df["efficiency"] = df["test_within5"] / np.sqrt(
        df["n_params"] * df["wall_train_s"].clip(lower=1)
    )
    # Bimodality indicator: mean/median ratio. 1.0 = symmetric, >>1 = heavy tail.
    df["bimodality"] = df["test_mean"] / df["test_median"].clip(lower=1e-6)

    df = df.sort_values("test_within5", ascending=False).reset_index(drop=True)
    print(f"loaded {n_raw} rows, {len(df)} after cleaning/dedup")
    return df


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def aggregate(df, x_col, filters=None):
    sub = df
    if filters:
        for col, val in filters.items():
            sub = sub[sub[col] == val]
    if len(sub) == 0:
        return pd.DataFrame(columns=[x_col, "mean", "std", "count"])
    return (
        sub.groupby(x_col)["test_within5"].agg(["mean", "std", "count"]).reset_index()
    )


def pareto_frontier(df, x_col):
    """(x, within5) Pareto front: minimize x, maximize within5."""
    s = df.sort_values(x_col).reset_index(drop=True)
    keep = []
    best = -np.inf
    for _, row in s.iterrows():
        if row["test_within5"] > best:
            keep.append(True)
            best = row["test_within5"]
        else:
            keep.append(False)
    return s[keep]


# ---------------------------------------------------------------------------
# Plot: main effects (8 panels + scatter underlay + mean ± std)
# ---------------------------------------------------------------------------


def plot_main_effects(df):
    panels = [
        ("width", "Width (hidden units)", True),
        ("depth", "Depth (hidden layers)", False),
        ("n_params", "Parameters", True),
        ("dataset_size", "Dataset size", True),
        ("lr", "Learning rate", True),
        ("batch_size", "Batch size", True),
        ("wall_train_s", "Wall-clock training time (s)", True),
        ("epochs", "Epochs", False),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for ax, (col, label, logx) in zip(axes.flat, panels):
        ax.scatter(
            df[col],
            df["test_within5"],
            alpha=0.2,
            s=12,
            c="C0",
            zorder=1,
            label="configs",
        )

        agg = aggregate(df, col).dropna(subset=[col])
        if len(agg) == 0:
            continue
        x = agg[col].values
        y = agg["mean"].values
        yerr = agg["std"].fillna(0).values

        if logx:
            ax.set_xscale("log")
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o-",
            capsize=3,
            alpha=0.9,
            color="C3",
            markersize=6,
            zorder=2,
            label="mean ± std",
        )
        ax.axhline(0.95, linestyle="--", color="gray", alpha=0.5, label="95% target")
        ax.set_xlabel(label)
        ax.set_ylabel("Test within 5%")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        best = np.argmax(y)
        ax.annotate(
            f"max {y[best]:.3f}",
            xy=(x[best], y[best]),
            xytext=(10, -18),
            textcoords="offset points",
            fontsize=8,
            color="C3",
        )
    axes.flat[0].legend(loc="lower right", fontsize=7)
    plt.suptitle(
        "Main effects: test within-5% vs each variable "
        "(points = individual runs, line = mean ± std)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_main_effects.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: Pareto frontiers (time, params, params×time)
# ---------------------------------------------------------------------------


def plot_pareto(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    df_work = df.copy()
    df_work["combined"] = df_work["n_params"] * df_work["wall_train_s"].clip(lower=1)

    for ax, x_col, xlabel in zip(
        axes,
        ["wall_train_s", "n_params", "combined"],
        [
            "Wall-clock training time (s)",
            "Parameter count",
            "params × training time (proxy for total compute)",
        ],
    ):
        ax.scatter(df_work[x_col], df_work["test_within5"], alpha=0.35, s=20, c="C0")
        ax.set_xscale("log")
        front = pareto_frontier(df_work, x_col)
        ax.plot(
            front[x_col],
            front["test_within5"],
            "o-",
            color="C3",
            label="Pareto frontier",
            markersize=8,
            linewidth=2,
        )
        ax.axhline(0.95, linestyle="--", color="gray", alpha=0.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test within 5%")
        ax.set_ylim(0, 1.02)
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Accuracy vs training time")
    axes[1].set_title("Accuracy vs deployed params")
    axes[2].set_title("Accuracy vs params × training time")
    plt.suptitle(
        "Pareto frontiers — best achievable accuracy for a given cost", fontsize=13
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_pareto.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: interaction heatmaps
# ---------------------------------------------------------------------------


def plot_interactions(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    def heat(ax, x_col, y_col, title):
        pivot = df.pivot_table(
            index=y_col, columns=x_col, values="test_within5", aggfunc="mean"
        )
        if pivot.empty:
            ax.set_visible(False)
            return
        im = ax.imshow(pivot.values, cmap="viridis", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(title)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if pd.notna(v):
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if v < 0.5 else "black",
                    )
        plt.colorbar(im, ax=ax, label="within 5%")

    heat(axes[0], "dataset_size", "width", "width × dataset_size")
    heat(axes[1], "lr", "batch_size", "lr × batch_size")
    heat(axes[2], "width", "depth", "depth × width")
    plt.suptitle("Interaction heatmaps (mean within-5% per cell)", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_interactions.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: per-operator accuracy
# ---------------------------------------------------------------------------


def plot_per_operator(df):
    ops = {
        "op_+": ("+", "C0"),
        "op_-": ("−", "C1"),
        "op_*": ("×", "C2"),
        "op_/": ("÷", "C3"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for col, (label, color) in ops.items():
        if col in df.columns:
            ax.scatter(
                df["test_within5"], df[col], alpha=0.35, s=20, label=label, c=color
            )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="diagonal")
    ax.set_xlabel("Overall within 5%")
    ax.set_ylabel("Per-operator within 5%")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("Per-operator vs overall accuracy")

    ax = axes[1]
    for col, (label, color) in ops.items():
        if col in df.columns:
            ax.scatter(df["n_params"], df[col], alpha=0.35, s=20, label=label, c=color)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters")
    ax.set_ylabel("Per-operator within 5%")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("Per-operator vs parameter count")

    plt.suptitle("Per-operator accuracy evolution", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_per_operator.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: coefficient saturation
# ---------------------------------------------------------------------------


def plot_coefficients(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for sym, color in [("*", "C2"), ("/", "C3")]:
        col = f"coef_{sym}_a"
        if col in df.columns:
            ax.scatter(
                df["test_within5"],
                df[col],
                alpha=0.35,
                s=20,
                label=f"{sym} coef_a",
                c=color,
            )
    ax.axhline(1.0, linestyle="--", color="gray", alpha=0.5, label="target 1.0")
    ax.set_xlabel("Overall within 5%")
    ax.set_ylabel("Slope coefficient on log_a")
    ax.set_ylim(0.98, 1.02)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("coef_a vs accuracy — saturates immediately")

    ax = axes[1]
    for sym, color, target in [("*", "C2", 1.0), ("/", "C3", -1.0)]:
        col = f"coef_{sym}_b"
        if col in df.columns:
            ax.scatter(
                df["test_within5"],
                df[col] - target,
                alpha=0.35,
                s=20,
                label=f"{sym} coef_b error",
                c=color,
            )
    ax.axhline(0.0, linestyle="--", color="gray", alpha=0.5, label="target 0")
    ax.set_xlabel("Overall within 5%")
    ax.set_ylabel("coef_b − target")
    ax.set_ylim(-0.005, 0.005)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("coef_b error vs accuracy — also saturated")

    plt.suptitle(
        "Coefficient saturation: linear map is learned at every accuracy level",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/05_coefficients.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: error distribution shape
# ---------------------------------------------------------------------------


def plot_error_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    s = df.sort_values("test_within5").reset_index(drop=True)
    x = np.arange(len(s))
    ax.fill_between(
        x,
        s["test_median"],
        s["test_p90"],
        alpha=0.25,
        color="C0",
        label="median–p90 band",
    )
    ax.plot(x, s["test_median"], label="median", color="C0", linewidth=2)
    ax.plot(x, s["test_p90"], label="p90", color="C1", linewidth=1.5)
    ax.plot(x, s["test_p99"], label="p99", color="C2", linewidth=1.5)
    ax.axhline(0.05, linestyle="--", color="gray", alpha=0.5, label="5% target")
    ax.set_xlabel("Config (sorted by within5)")
    ax.set_ylabel("Relative error")
    ax.set_ylim(0, min(1.0, float(s["test_p99"].max()) * 1.15 + 1e-3))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Error quantiles per config")

    ax = axes[1]
    ax.scatter(df["test_within5"], df["bimodality"], alpha=0.4, s=20, c="C0")
    ax.axhline(1.0, linestyle="--", color="gray", alpha=0.5)
    ax.set_yscale("log")
    ax.set_xlabel("Overall within 5%")
    ax.set_ylabel("mean / median (bimodality indicator, log)")
    ax.grid(True, alpha=0.3)
    ax.set_title("Mean/median ratio — 1 = tight, >>1 = heavy tail")

    plt.suptitle("Error distribution shape", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/06_error_distribution.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: overfit gap
# ---------------------------------------------------------------------------


def plot_gap(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    specs = [
        ("n_params", "Parameters", True),
        ("dataset_size", "Dataset size", True),
        ("wall_train_s", "Training time (s)", True),
    ]
    for ax, (col, label, logx) in zip(axes, specs):
        ax.scatter(df[col], df["overfit_gap"], alpha=0.4, s=20, c="C0")
        ax.axhline(0, linestyle="--", color="gray", alpha=0.5)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("train within5 − test within5")
        ax.grid(True, alpha=0.3)
    axes[0].set_title("Overfit gap vs params")
    axes[1].set_title("Overfit gap vs dataset size")
    axes[2].set_title("Overfit gap vs training time")
    plt.suptitle(
        "Overfit gap — near zero means no regularization needed yet", fontsize=13
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/07_overfit_gap.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: learning curves for top configs
# ---------------------------------------------------------------------------


def plot_learning_curves(df):
    cols = ["loss_e1", "loss_e5", "loss_e10", "loss_e25", "loss_e50"]
    epochs = [1, 5, 10, 25, 50]
    top = df.nlargest(6, "test_within5")

    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = 0
    for _, row in top.iterrows():
        pairs = [(e, row.get(c)) for c, e in zip(cols, epochs) if pd.notna(row.get(c))]
        if len(pairs) < 2:
            continue
        xs, ys = zip(*pairs)
        label = (
            f"{row['hidden_layers']} lr={row['lr']:.4f} "
            f"n={row['dataset_size'] // 1000}k w5={row['test_within5']:.3f}"
        )
        ax.plot(xs, ys, "o-", label=label, alpha=0.8)
        plotted += 1

    if plotted == 0:
        plt.close()
        return
    ax.set_xscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_title("Learning curves — top configs")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/08_learning_curves.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: seed variance
# ---------------------------------------------------------------------------


def plot_seed_variance(df):
    config_cols = ["hidden_layers", "lr", "batch_size", "epochs", "dataset_size"]
    multi = df.groupby(config_cols).filter(lambda g: g["seed"].nunique() > 1)
    if len(multi) == 0:
        return
    grouped = (
        multi.groupby(config_cols)["test_within5"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .dropna(subset=["std"])
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(grouped))
    ax.bar(x, grouped["mean"], yerr=grouped["std"], capsize=5, alpha=0.75, color="C0")
    labels = [
        f"{r['hidden_layers']}\nlr={r['lr']}, n={r['dataset_size'] // 1000}k"
        for _, r in grouped.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Test within 5% (mean ± std over seeds)")
    ax.set_title(f"Seed variance ({len(grouped)} multi-seed configs)")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/09_seed_variance.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: per-operator difficulty (binned by overall accuracy)
# ---------------------------------------------------------------------------


def plot_operator_difficulty(df):
    ops = {
        "op_+": ("+", "C0"),
        "op_-": ("−", "C1"),
        "op_*": ("×", "C2"),
        "op_/": ("÷", "C3"),
    }
    df_b = df.copy()
    df_b["w5_bin"] = pd.cut(df_b["test_within5"], bins=np.arange(0, 1.05, 0.1))

    fig, ax = plt.subplots(figsize=(10, 6))
    for col, (label, color) in ops.items():
        if col not in df_b.columns:
            continue
        agg = (
            df_b.groupby("w5_bin", observed=True)[col]
            .agg(["mean", "std"])
            .reset_index()
        )
        agg = agg.dropna(subset=["w5_bin"])
        if len(agg) == 0:
            continue
        xs = [b.mid for b in agg["w5_bin"]]
        ax.errorbar(
            xs,
            agg["mean"],
            yerr=agg["std"].fillna(0),
            fmt="o-",
            label=label,
            color=color,
            capsize=3,
        )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="diagonal")
    ax.set_xlabel("Overall within 5% (bin center)")
    ax.set_ylabel("Per-operator within 5%")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "Per-operator difficulty vs overall accuracy\n"
        "At low accuracy, ÷ > × > − > +; at high accuracy they converge"
    )
    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}/10_operator_difficulty.png", dpi=120, bbox_inches="tight"
    )
    plt.close()


# ---------------------------------------------------------------------------
# Plot: top configs bar chart
# ---------------------------------------------------------------------------


def plot_top_configs(df, n=15):
    top = df.nlargest(n, "test_within5").sort_values("test_within5")
    fig, ax = plt.subplots(figsize=(13, 8))
    labels = [
        f"{r['hidden_layers']} lr={r['lr']:.4f} bs={r['batch_size']} "
        f"n={r['dataset_size'] // 1000}k ep={r['epochs']}"
        for _, r in top.iterrows()
    ]
    ax.barh(
        range(len(top)),
        top["test_within5"],
        color=plt.cm.viridis(np.linspace(0.3, 0.9, len(top))),
    )
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.axvline(0.95, linestyle="--", color="gray", alpha=0.5)
    ax.set_xlabel("Test within 5%")
    for i, (_, r) in enumerate(top.iterrows()):
        ax.text(
            r["test_within5"] + 0.004,
            i,
            f"{r['test_within5']:.3f} ({r['wall_train_s']:.0f}s, "
            f"{r['n_params'] // 1000}k p)",
            va="center",
            fontsize=7,
        )
    ax.set_title(f"Top {n} configs by test within 5%")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/11_top_configs.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Plot: correlation matrix
# ---------------------------------------------------------------------------


def plot_correlations(df):
    cols = [
        "n_params",
        "width",
        "depth",
        "lr",
        "batch_size",
        "epochs",
        "dataset_size",
        "wall_train_s",
        "test_within5",
    ]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(v) > 0.5 else "black",
            )
    plt.colorbar(im, ax=ax)
    ax.set_title("Correlation matrix (Pearson) — target is test_within5")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/12_correlations.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Per-sweep slices (saved as CSVs for citation)
# ---------------------------------------------------------------------------


def write_slices(df):
    # Data-size sweep
    s = df[
        (df["hidden_layers"] == "128x128x128")
        & (df["lr"] == 0.001)
        & (df["batch_size"] == 256)
        & (df["epochs"] == 50)
    ]
    s[["dataset_size", "wall_train_s", "test_within5"]].sort_values(
        "dataset_size"
    ).to_csv(f"{OUTPUT_DIR}/slice_data_size.csv", index=False)

    # LR sweep
    s = df[
        (df["hidden_layers"] == "128x128x128")
        & (df["batch_size"] == 256)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ]
    s[["lr", "test_within5"]].sort_values("lr").to_csv(
        f"{OUTPUT_DIR}/slice_lr.csv", index=False
    )

    # Width sweep (depth 3, bs 256, 80k)
    s = df[
        (df["depth"] == 3)
        & (df["lr"] == 0.001)
        & (df["batch_size"] == 256)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ]
    s[["width", "n_params", "wall_train_s", "test_within5"]].sort_values(
        "width"
    ).to_csv(f"{OUTPUT_DIR}/slice_width.csv", index=False)

    # Depth sweep (width 128)
    s = df[
        (df["width"] == 128)
        & (df["lr"] == 0.001)
        & (df["batch_size"] == 256)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ]
    s[["depth", "n_params", "wall_train_s", "test_within5"]].sort_values(
        "depth"
    ).to_csv(f"{OUTPUT_DIR}/slice_depth.csv", index=False)

    # Batch sweep (128x128x128, lr 0.001, 80k)
    s = df[
        (df["hidden_layers"] == "128x128x128")
        & (df["lr"] == 0.001)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ]
    s[["batch_size", "wall_train_s", "test_within5"]].sort_values("batch_size").to_csv(
        f"{OUTPUT_DIR}/slice_batch.csv", index=False
    )


# ---------------------------------------------------------------------------
# Summary text
# ---------------------------------------------------------------------------


def write_summary(df):
    L = []
    L.append("=" * 72)
    L.append("SWEEP ANALYSIS SUMMARY")
    L.append("=" * 72)
    L.append(f"configs analyzed: {len(df)}")
    L.append(f"seeds: {sorted(df['seed'].unique().tolist())}")
    L.append(
        f"accuracy range: [{df['test_within5'].min():.4f}, "
        f"{df['test_within5'].max():.4f}]"
    )
    L.append("")

    def section(title, df_sub, cols):
        L.append("-" * 72)
        L.append(title)
        L.append("-" * 72)
        if len(df_sub) == 0:
            L.append("  (no matching runs)")
            L.append("")
            return
        header = "  ".join(f"{c:>14}" for c in cols)
        L.append("  " + header)
        for _, r in df_sub.iterrows():
            row = []
            for c in cols:
                v = r.get(c)
                if isinstance(v, float):
                    row.append(f"{v:>14.4f}")
                else:
                    row.append(f"{v!s:>14}")
            L.append("  " + "  ".join(row))
        L.append("")

    # Data size
    sub = df[
        (df["hidden_layers"] == "128x128x128")
        & (df["lr"] == 0.001)
        & (df["batch_size"] == 256)
        & (df["epochs"] == 50)
    ].sort_values("dataset_size")
    section(
        "DATA SIZE SWEEP (128x128x128, lr=0.001, bs=256, 50 ep)",
        sub,
        ["dataset_size", "wall_train_s", "test_within5"],
    )

    # LR
    sub = df[
        (df["hidden_layers"] == "128x128x128")
        & (df["batch_size"] == 256)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ].sort_values("lr")
    section("LR SWEEP (128x128x128, bs=256, 80k, 50 ep)", sub, ["lr", "test_within5"])

    # Width
    sub = df[
        (df["depth"] == 3)
        & (df["lr"] == 0.001)
        & (df["batch_size"] == 256)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ].sort_values("width")
    section(
        "WIDTH SWEEP (depth 3, lr=0.001, bs=256, 80k, 50 ep)",
        sub,
        ["width", "n_params", "wall_train_s", "test_within5"],
    )

    # Depth
    sub = df[
        (df["width"] == 128)
        & (df["lr"] == 0.001)
        & (df["batch_size"] == 256)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ].sort_values("depth")
    section(
        "DEPTH SWEEP (width 128, lr=0.001, bs=256, 80k, 50 ep)",
        sub,
        ["depth", "n_params", "wall_train_s", "test_within5"],
    )

    # Batch
    sub = df[
        (df["hidden_layers"] == "128x128x128")
        & (df["lr"] == 0.001)
        & (df["dataset_size"] == 80000)
        & (df["epochs"] == 50)
    ].sort_values("batch_size")
    section(
        "BATCH SWEEP (128x128x128, lr=0.001, 80k, 50 ep)",
        sub,
        ["batch_size", "wall_train_s", "test_within5"],
    )

    # Top 15
    top = df.nlargest(15, "test_within5")
    L.append("-" * 72)
    L.append("TOP 15 CONFIGS BY WITHIN5")
    L.append("-" * 72)
    for _, r in top.iterrows():
        L.append(
            f"  w5={r['test_within5']:.4f}  {r['hidden_layers']:>22}  "
            f"lr={r['lr']:.4f}  bs={r['batch_size']:>4}  "
            f"n={r['dataset_size']:>7}  ep={r['epochs']:>3}  "
            f"time={r['wall_train_s']:>6.0f}s  params={r['n_params']:>7}"
        )
    L.append("")

    # Top efficiency
    top_eff = df.nlargest(10, "efficiency")
    L.append("-" * 72)
    L.append("TOP 10 BY EFFICIENCY  (within5 / sqrt(params × time))")
    L.append("-" * 72)
    for _, r in top_eff.iterrows():
        L.append(
            f"  eff={r['efficiency']:.5f}  w5={r['test_within5']:.4f}  "
            f"{r['hidden_layers']:>22}  lr={r['lr']:.4f}  "
            f"n={r['dataset_size']:>7}  params={r['n_params']:>7}  "
            f"time={r['wall_train_s']:>6.0f}s"
        )
    L.append("")

    # Seed variance
    config_cols = ["hidden_layers", "lr", "batch_size", "epochs", "dataset_size"]
    multi = df.groupby(config_cols)["test_within5"].agg(["mean", "std", "count"])
    multi = multi[multi["count"] > 1]
    L.append("-" * 72)
    L.append("SEED VARIANCE")
    L.append("-" * 72)
    if len(multi) > 0:
        L.append(f"  {len(multi)} configs tested with multiple seeds")
        L.append(f"  mean of within-config std: {multi['std'].mean():.4f}")
        L.append(f"  max of within-config std:  {multi['std'].max():.4f}")
        L.append(
            f"  suggest 2-sigma noise floor ≈ {2 * multi['std'].mean():.4f} "
            f"(differences smaller than this are noise)"
        )
    else:
        L.append("  (no multi-seed configs)")
    L.append("")

    # Per-operator at top
    top20 = df.nlargest(20, "test_within5")
    L.append("-" * 72)
    L.append("PER-OPERATOR ACCURACY (averaged over top 20 configs)")
    L.append("-" * 72)
    for op in ["op_+", "op_-", "op_*", "op_/"]:
        if op in top20.columns:
            L.append(f"  {op}: mean={top20[op].mean():.4f}  std={top20[op].std():.4f}")
    L.append("")

    # Coefficient saturation
    L.append("-" * 72)
    L.append("COEFFICIENT SATURATION (target for * : (a,b)=(1,1);  for / : (1,-1))")
    L.append("-" * 72)
    for sym in ["*", "/"]:
        ca, cb = f"coef_{sym}_a", f"coef_{sym}_b"
        if ca in df.columns:
            L.append(
                f"  {sym}: coef_a mean={df[ca].mean():.4f} "
                f"std={df[ca].std():.5f} "
                f"range=[{df[ca].min():.4f},{df[ca].max():.4f}]"
            )
            L.append(
                f"  {sym}: coef_b mean={df[cb].mean():.4f} "
                f"std={df[cb].std():.5f} "
                f"range=[{df[cb].min():.4f},{df[cb].max():.4f}]"
            )
    L.append("")

    text = "\n".join(L)
    with open(f"{OUTPUT_DIR}/summary.txt", "w") as f:
        f.write(text)
    print(text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"{INPUT_CSV} not found in current directory")

    df = load_and_clean(INPUT_CSV)
    df.to_csv(f"{OUTPUT_DIR}/clean.csv", index=False)

    print("\nGenerating plots...")
    plot_main_effects(df)
    plot_pareto(df)
    plot_interactions(df)
    plot_per_operator(df)
    plot_coefficients(df)
    plot_error_distribution(df)
    plot_gap(df)
    plot_learning_curves(df)
    plot_seed_variance(df)
    plot_operator_difficulty(df)
    plot_top_configs(df)
    plot_correlations(df)
    print("  12 plots written.")

    write_slices(df)
    print("  slice CSVs written.")

    write_summary(df)
    print(f"\nAll outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
