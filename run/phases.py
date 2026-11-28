"""Phase configs.

Fixes:
  * phase 6 key includes p_cancel, mode, pool_size
  * resolve_recipe and phase_6 no longer drop diverged rows (they are at
    within5=0 already, so including them correctly penalises risky LRs)
  * phase 2 uses mode="pool"
"""

import json
import os
import numpy as np

# Anchored at the repo root: calibration.json is written by sweep.py into
# results/. A bare name would resolve against the CWD and silently miss it.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
CALIBRATION_PATH = os.path.join(RESULTS_DIR, "calibration.json")

P1A_LRS = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]
P1A_STEPS = [5_000, 10_000, 20_000, 40_000, 80_000, 160_000]
P1B_BS = [64, 128, 256, 512, 1024, 2048]
P1B_LRS = [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]
P1B_SAMPLES = 10_240_000
P1C_W = [32, 64, 128, 256, 512]
P1C_D = [1, 2, 3, 4, 6]
P1C_LRS = [1e-3, 3e-3, 1e-2]

DEFAULT_SEEDS = [42, 43, 44, 45]
P6_SEEDS = [100, 101, 102, 103, 104, 105, 106, 107]


def _online(
    hl,
    lr,
    bs,
    steps,
    p_cancel=0.0,
    activation="relu",
    loss="mse",
    layer_norm=False,
    seeds=None,
    phase=None,
):
    return {
        "hidden_layers": list(hl),
        "lr": lr,
        "batch_size": bs,
        "total_steps": steps,
        "mode": "online",
        "scheduler": "cosine_warmup",
        "p_cancel": p_cancel,
        "activation": activation,
        "loss": loss,
        "layer_norm": layer_norm,
        "seeds": list(seeds) if seeds else list(DEFAULT_SEEDS),
        "phase": phase,
    }


def _legacy(hl, lr, bs, dataset_size, epochs, seeds):
    iters = max(1, dataset_size // bs)
    return {
        "hidden_layers": list(hl),
        "lr": lr,
        "batch_size": bs,
        "total_steps": epochs * iters,
        "mode": "legacy",
        "dataset_size": dataset_size,
        "epochs": epochs,
        "seeds": list(seeds),
        "phase": "0c",
    }


def phase_0c():
    return [
        _legacy([128, 128, 128], 1e-3, 256, 80_000, 50, [42, 43, 44]),
        _legacy([128, 128], 3e-3, 128, 160_000, 50, [42, 43, 44]),
        _legacy([512, 512, 512], 1e-3, 256, 160_000, 50, [42, 43, 44]),
    ]


def phase_1a():
    return [
        _online([128, 128, 128], lr, 256, steps, phase="1a")
        for steps in P1A_STEPS
        for lr in P1A_LRS
    ]


def phase_1b():
    out = []
    for bs in P1B_BS:
        steps = P1B_SAMPLES // bs
        for lr in P1B_LRS:
            out.append(_online([128, 128, 128], lr, bs, steps, phase="1b"))
    return out


def phase_1c():
    out = []
    for w in P1C_W:
        for d in P1C_D:
            for lr in P1C_LRS:
                out.append(_online([w] * d, lr, 256, 40_000, phase="1c"))
    out.sort(key=lambda c: c["hidden_layers"][0] ** 2 * len(c["hidden_layers"]))
    return out


def resolve_recipe(runs_csv, out_path="recipe.json", phase_filter="1c"):
    """Best LR per arch on phase_filter runs.

    Diverged rows are kept: they already have within5=0 (see run_one), so
    including them correctly penalises LRs where some seeds diverged."""
    import pandas as pd

    df = pd.read_csv(runs_csv)
    if "phase" in df.columns:
        df = df[df["phase"] == phase_filter]
    if df.empty:
        print(f"[recipe] no rows in phase {phase_filter}")
        return {}

    agg = (
        df.groupby(["hidden_layers", "lr"])["within5"]
        .agg(["mean", "count"])
        .reset_index()
    )
    best = agg.sort_values("mean", ascending=False).drop_duplicates("hidden_layers")
    recipe = {row["hidden_layers"]: float(row["lr"]) for _, row in best.iterrows()}
    with open(out_path, "w") as f:
        json.dump(recipe, f, indent=2)
    return recipe


def _best_lr(recipe, hl):
    key = "x".join(str(x) for x in hl)
    if key not in recipe:
        print(f"[recipe] WARN missing {key}, fallback lr=1e-3")
        return 1e-3
    return recipe[key]


def phase_2(recipe):
    out = []
    for hl in ([128, 128, 128], [256, 256, 256]):
        lr = _best_lr(recipe, hl)
        out.append(_online(hl, lr, 256, 40_000, phase="2"))
        for N in (10_000, 40_000, 160_000, 640_000, 2_560_000):
            c = _online(hl, lr, 256, 40_000, phase="2")
            c["mode"] = "pool"
            c["pool_size"] = N
            out.append(c)
    return out


def phase_3(recipe):
    hl = [256, 256, 256]
    lr = _best_lr(recipe, hl)
    return [
        _online(hl, lr, 256, 80_000, p_cancel=p, phase="3")
        for p in (0.0, 0.1, 0.3, 0.6)
    ]


def phase_4(recipe):
    hl = [256, 256, 256]
    lr = _best_lr(recipe, hl)
    out = []
    for act in ("silu", "gelu"):
        for mult in (0.5, 1.0, 2.0):
            out.append(_online(hl, lr * mult, 256, 80_000, activation=act, phase="4"))
    for loss in ("l1", "huber"):
        for mult in (0.5, 1.0, 2.0):
            out.append(_online(hl, lr * mult, 256, 80_000, loss=loss, phase="4"))
    for mult in (0.5, 1.0, 2.0):
        out.append(_online(hl, lr * mult, 256, 80_000, layer_norm=True, phase="4"))
    return out


def phase_5(n_points=64):
    from scipy.stats import qmc

    sampler = qmc.Sobol(d=5, scramble=True, seed=7)
    pts = sampler.random(n_points * 3)

    calib = None
    if os.path.exists(CALIBRATION_PATH):
        with open(CALIBRATION_PATH) as f:
            calib = json.load(f)

    def est(cfg):
        if not calib:
            return 0.0
        w = cfg["hidden_layers"][0]
        d = len(cfg["hidden_layers"])
        bs = cfg["batch_size"]
        S = len(cfg["seeds"])
        for r in calib:
            if r["width"] == w and r["depth"] == d and r["bs"] == bs and r["S"] == S:
                return cfg["total_steps"] / max(r["steps_per_s"], 1e-9)
        return 0.0

    out = []
    for u in pts:
        w = (
            int(
                np.round(
                    10 ** (np.log10(32) + u[0] * (np.log10(768) - np.log10(32))) / 16
                )
            )
            * 16
        )
        w = max(32, min(768, w))
        d = 1 + int(u[1] * 6)
        lr = 10 ** (np.log10(3e-4) + u[2] * (np.log10(3e-2) - np.log10(3e-4)))
        bs = 2 ** int(np.round(np.log2(64) + u[3] * (np.log2(2048) - np.log2(64))))
        steps = int(
            10 ** (np.log10(5_000) + u[4] * (np.log10(200_000) - np.log10(5_000)))
        )
        cfg = _online([w] * d, lr, bs, steps, seeds=[42, 43], phase="5")
        if steps * bs > 3e7:
            continue
        if est(cfg) > 300:
            continue
        out.append(cfg)
        if len(out) >= n_points:
            break
    return out


def phase_6(recipe, phase_1_5_runs_csv, n_candidates=8, n_double_steps=3):
    """Confirmation on fresh seeds.

    Key includes p_cancel, mode, pool_size so a Phase 2 pool run or a Phase 3
    cancel run cannot be picked as a winner and then silently re-run as online.
    Diverged rows are kept (already at within5=0) — see resolve_recipe.
    """
    import pandas as pd

    if not phase_1_5_runs_csv or not os.path.exists(phase_1_5_runs_csv):
        print("[phase6] merged runs missing — skipping")
        return []
    df = pd.read_csv(phase_1_5_runs_csv)
    df = df[df["phase"].isin(["1a", "1b", "1c", "2", "3", "4", "5"])]
    if df.empty:
        return []
    df = df.copy()
    df["train_flops"] = 6 * df["n_params"] * df["steps"] * df["batch_size"]

    group_keys = [
        "hidden_layers",
        "lr",
        "batch_size",
        "steps",
        "activation",
        "loss",
        "layer_norm",
        "p_cancel",
        "mode",
        "pool_size",
    ]
    # drop absent columns (e.g. pool_size may be NaN for online runs)
    agg = (
        df.groupby(group_keys, dropna=False)
        .agg(
            within5=("within5", "mean"),
            n_params=("n_params", "first"),
            train_flops=("train_flops", "first"),
        )
        .reset_index()
    )

    def pareto(front_df, x_col):
        pts = front_df.sort_values(x_col)
        best, keep = -1.0, []
        for _, row in pts.iterrows():
            if row["within5"] > best:
                best = row["within5"]
                keep.append(row)
        return pd.DataFrame(keep)

    pool = pd.concat(
        [pareto(agg, "train_flops"), pareto(agg, "n_params")]
    ).drop_duplicates(
        ["hidden_layers", "lr", "batch_size", "steps", "p_cancel", "mode", "pool_size"]
    )

    above = pool[pool["within5"] >= 0.95].sort_values("train_flops")
    if above.empty:
        above = pool.sort_values("within5", ascending=False).head(n_candidates)
    else:
        idx = np.linspace(0, len(above) - 1, n_candidates).astype(int)
        above = above.iloc[idx]

    def _as_cfg(row, steps_mult=1):
        hl = [int(x) for x in str(row["hidden_layers"]).split("x")]
        c = _online(
            hl,
            float(row["lr"]),
            int(row["batch_size"]),
            int(row["steps"]) * steps_mult,
            activation=str(row["activation"]),
            loss=str(row["loss"]),
            layer_norm=bool(row["layer_norm"]),
            seeds=P6_SEEDS,
            phase="6",
        )
        # carry through p_cancel / mode / pool_size so the config is faithful
        try:
            if not pd.isna(row.get("p_cancel", float("nan"))):
                c["p_cancel"] = float(row["p_cancel"])
        except (TypeError, ValueError):
            pass
        mode = str(row.get("mode", "online"))
        if mode == "pool":
            c["mode"] = "pool"
            try:
                c["pool_size"] = int(row["pool_size"])
            except (TypeError, ValueError):
                c["pool_size"] = 40_000
        return c

    out = []
    for _, row in above.iterrows():
        out.append(_as_cfg(row))
    for _, row in (
        agg.sort_values("within5", ascending=False).head(n_double_steps).iterrows()
    ):
        c = _as_cfg(row, steps_mult=2)
        c["phase"] = "6x2"
        out.append(c)

    out += [
        _legacy([128, 128], 3e-3, 128, 160_000, 50, P6_SEEDS),
        _legacy([256, 256, 256], 3e-3, 512, 150_000, 50, P6_SEEDS),
        _legacy([512, 512, 512], 1e-3, 256, 160_000, 50, P6_SEEDS),
        _legacy([128, 128, 128], 1e-3, 256, 80_000, 50, P6_SEEDS),
    ]
    for c in out:
        if c["mode"] == "legacy":
            c["phase"] = "6"
    return out


PHASE_BUILDERS = {
    "0c": lambda r, runs: phase_0c(),
    "1a": lambda r, runs: phase_1a(),
    "1b": lambda r, runs: phase_1b(),
    "1c": lambda r, runs: phase_1c(),
    "2": lambda r, runs: phase_2(r),
    "3": lambda r, runs: phase_3(r),
    "4": lambda r, runs: phase_4(r),
    "5": lambda r, runs: phase_5(),
    "6": lambda r, runs: phase_6(r, runs),
}
