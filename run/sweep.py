"""Sweep harness CLI.

Bugs fixed:
  * spawn multiprocessing context (forked CUDA children were crashing)
  * test sets and stats caches pre-computed in the parent before spawn
  * cache keys include HARNESS_VERSION + data signature
  * T_fresh evaluated for phase 6, columns added
  * pool_size / dataset_size in schema; train_within5 computed for pool mode
  * check-gate uses legacy_within5
  * --steps-scale does not touch legacy configs
  * --phases filters run
  * merge globs shards and deduplicates on (config_hash, seed)
  * time estimates fit a linear model from calibration; calibration has a
    warm-up run
  * deadline guard skipped when phase 6 is not in the current plan
  * env.json written in parent before spawn (safe under spawn)
  * CUDA graph NOT implemented — logged in env.json under needs_cudagraph if
    calibration throughput on 128^3 @ bs256 @ S=4 is below 1500 steps/s
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
import traceback
import multiprocessing as mp

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

import tokenizer
import common as C
import data as D
import metrics as MET
import model as M
import phases as P
import training as T

HARNESS_VERSION = "v2.2.0"
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STATS_SEED = 0
STATS_ROWS = 1_000_000

# Reference CSVs live in data/, NOT next to this file. An earlier revision
# shipped stale truncated copies (train 5k/test 1k rows, generated at
# MAX_EXPONENT=5 => inputs +-4 decades). Bare relative names resolved against
# the CWD, so running from another directory silently built T_legacy from the
# stale 1k/+-4 copy while check-gate compared against numbers measured on the
# real 20k/+-5 set. Anchor both paths unconditionally.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
T_LEGACY_CSV = os.path.join(DATA_DIR, "test_fixed.csv")
TRAIN_LEGACY_CSV = os.path.join(DATA_DIR, "train_fixed.csv")
MODELS_DIR = os.path.join(RESULTS_DIR, "checkpoints")


def job_id(cfg):
    payload = {
        "cfg": cfg,
        "seeds": list(cfg["seeds"]),
        "mode": cfg["mode"],
        "version": HARNESS_VERSION,
    }
    return hashlib.md5(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def scale_cfg(cfg, steps_scale):
    c = dict(cfg)
    # NEVER scale legacy — it uses an epoch-based schedule
    if "total_steps" in c and c.get("mode") != "legacy":
        c["total_steps"] = max(100, int(round(c["total_steps"] * steps_scale)))
    return c


# --------------------------------------------------------------------------
# Test sets (built once, cached with data signature)
# --------------------------------------------------------------------------


def _test_sets_path():
    return C.cache_path("test_sets.pt", HARNESS_VERSION)


def make_test_sets(device):
    path = _test_sets_path()
    if os.path.exists(path):
        return torch.load(path, map_location="cpu")

    print("[data] building test sets …")
    obj = {}

    inp, tgt, _, _ = D.sample_batch_persistent(
        D.make_generators([STATS_SEED + 500], device="cpu"),
        400_000,
        device="cpu",
        p_cancel=0.0,
    )
    obj["T_main"] = {"inputs": inp[0], "targets": tgt[0]}

    inp, tgt, _, _ = D.generate_cancel_set(STATS_SEED + 501, 200_000, device="cpu")
    obj["T_cancel"] = {"inputs": inp, "targets": tgt}

    inp, tgt, _, _ = D.sample_batch_persistent(
        D.make_generators([STATS_SEED + 999_999], device="cpu"),
        1_000_000,
        device="cpu",
        p_cancel=0.0,
    )
    obj["T_fresh"] = {"inputs": inp[0], "targets": tgt[0]}

    if os.path.exists(T_LEGACY_CSV):
        import pandas as pd

        raw = pd.read_csv(T_LEGACY_CSV, header=None).values.astype(np.float32)
        obj["T_legacy"] = {
            "inputs": torch.from_numpy(raw[:, : D.INPUT_SIZE]).contiguous(),
            "targets": torch.from_numpy(
                raw[:, D.INPUT_SIZE : D.INPUT_SIZE + D.OUTPUT_SIZE]
            ).contiguous(),
        }

    obj["kappa_coverage_T_main"] = D.kappa_coverage(obj["T_main"]["inputs"])
    torch.save(obj, path)
    print(f"[data] kappa coverage T_main: {obj['kappa_coverage_T_main']}")
    return obj


def get_stats(mode, n_rows=None, legacy_csv=None):
    """Compute cached standardisation stats.

    Online and pool share one cache (both use 1M freshly generated rows).
    Legacy has a per-`n_rows` cache so it matches what the old code did.
    """
    if mode == "legacy":
        cache = C.cache_path(f"stats_legacy_{n_rows}.json", HARNESS_VERSION)
        if os.path.exists(cache):
            with open(cache) as f:
                return json.load(f)
        stats = D.stats_from_csv(legacy_csv, n_rows=n_rows)
    else:
        cache = C.cache_path("stats_online.json", HARNESS_VERSION)
        if os.path.exists(cache):
            with open(cache) as f:
                return json.load(f)
        inp, tgt, _, _ = D.sample_batch_persistent(
            D.make_generators([STATS_SEED]), STATS_ROWS, device="cpu"
        )
        stats = D.stats_from_tensors(inp[0], tgt[0])
    with open(cache, "w") as f:
        json.dump(stats, f, indent=2)
    return stats


# --------------------------------------------------------------------------
# Sampler
# --------------------------------------------------------------------------


def make_sampler(cfg, device):
    mode = cfg["mode"]
    seeds = cfg["seeds"]
    bs = cfg["batch_size"]

    if mode == "online":
        return T.OnlineSampler(seeds, bs, cfg.get("p_cancel", 0.0), device=device)
    if mode == "pool":
        inp, tgt = D.generate_pool(
            seeds, cfg["pool_size"], device="cpu", p_cancel=cfg.get("p_cancel", 0.0)
        )
        return T.PoolSampler(inp, tgt, bs, seed=seeds[0])
    if mode == "legacy":
        return T.LegacySampler(TRAIN_LEGACY_CSV, cfg["dataset_size"], seeds, bs)
    raise ValueError(mode)


# --------------------------------------------------------------------------
# Single job
# --------------------------------------------------------------------------


def run_one(cfg, jid, device, test_sets):
    mode = cfg["mode"]
    seeds = cfg["seeds"]
    stats = get_stats(
        mode,
        n_rows=cfg.get("dataset_size") if mode == "legacy" else None,
        legacy_csv=TRAIN_LEGACY_CSV if mode == "legacy" else None,
    )

    model = M.BatchedMLP(
        D.INPUT_SIZE,
        D.OUTPUT_SIZE,
        cfg["hidden_layers"],
        n_seeds=len(seeds),
        seed_list=seeds,
        activation=cfg.get("activation", "relu"),
        layer_norm=cfg.get("layer_norm", False),
        device=device,
    )
    n_params_per_seed = sum(p.numel() for p in model.parameters()) // len(seeds)

    sampler = make_sampler(cfg, device)

    # Deterministic curve subsample
    gen = torch.Generator().manual_seed(0xCAFE)
    sub_idx = torch.randperm(test_sets["T_main"]["inputs"].size(0), generator=gen)[
        :20_000
    ]
    sub_in = test_sets["T_main"]["inputs"][sub_idx]
    sub_tg = test_sets["T_main"]["targets"][sub_idx]

    def curve_fn(model_):
        preds = T.evaluate_all_seeds(model_, sub_in, sub_tg, stats, device)
        w5s = []
        for s in range(preds.size(0)):
            sc, _ = MET.compute_metrics(sub_in, preds[s], sub_tg)
            w5s.append(sc["within5"])
        return float(np.mean(w5s))

    curve_points = set(np.linspace(0, cfg["total_steps"] - 1, 10).astype(int).tolist())

    result = T.train_batched(
        model,
        sampler,
        stats,
        cfg,
        device,
        curve_points=curve_points,
        curve_eval_fn=curve_fn,
        log_every=500,
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, f"{jid}.pt"))

    # Evaluate T_fresh only for Phase 6
    eval_fresh = str(cfg.get("phase", "")).startswith("6")
    wanted = ["T_main", "T_legacy", "T_cancel"]
    if eval_fresh:
        wanted.append("T_fresh")
    test_set_data = {}
    for name in wanted:
        if name not in test_sets:
            continue
        ts = test_sets[name]
        preds = T.evaluate_all_seeds(model, ts["inputs"], ts["targets"], stats, device)
        test_set_data[name] = {
            "inputs": ts["inputs"],
            "targets": ts["targets"],
            "preds": preds,
        }

    # Train-slice within5 for pool mode
    train_within5_mean = float("nan")
    if mode == "pool":
        tr_n = min(20_000, sampler.N)
        tr_in = sampler.inp[0][:tr_n]
        tr_tg = sampler.tgt[0][:tr_n]
        tr_preds = T.evaluate_all_seeds(model, tr_in, tr_tg, stats, device)
        w5s = []
        for s in range(len(seeds)):
            sc, _ = MET.compute_metrics(tr_in, tr_preds[s], tr_tg)
            w5s.append(sc["within5"])
        train_within5_mean = float(np.mean(w5s))

    run_common = {
        "config_hash": jid,
        "phase": cfg.get("phase", ""),
        "mode": mode,
        "hidden_layers": "x".join(str(x) for x in cfg["hidden_layers"]),
        "n_params": n_params_per_seed,
        "steps": cfg["total_steps"],
        "batch_size": cfg["batch_size"],
        "samples_seen": cfg["total_steps"] * cfg["batch_size"],
        "train_flops": 6 * n_params_per_seed * cfg["total_steps"] * cfg["batch_size"],
        "wall_train_s": result["wall_train_s"],
        "steps_per_s": cfg["total_steps"] / max(result["wall_train_s"], 1e-9),
        "final_loss": result["final_loss"],
        "lr": cfg["lr"],
        "activation": cfg.get("activation", "relu"),
        "loss": cfg.get("loss", "mse"),
        "layer_norm": int(cfg.get("layer_norm", False)),
        "p_cancel": cfg.get("p_cancel", 0.0),
        "pool_size": cfg.get("pool_size", np.nan),
        "dataset_size": cfg.get("dataset_size", np.nan),
        "n_seeds": len(seeds),
        "seed_list": ",".join(str(s) for s in seeds),
        "train_within5": train_within5_mean,
    }

    run_rows, bin_rows = [], []
    for i, seed_val in enumerate(seeds):
        row = {
            **run_common,
            "seed": seed_val,
            "diverged": int(result["diverged_per_seed"][i]),
        }

        if result["diverged_per_seed"][i]:
            row.update(
                {"within5": 0.0, "within1": 0.0, "within0_5": 0.0, "n_nonzero": 0}
            )
            run_rows.append(row)
            continue

        if "T_main" in test_set_data:
            td = test_set_data["T_main"]
            sc, pr = MET.compute_metrics(td["inputs"], td["preds"][i], td["targets"])
            row.update(sc)
            row.update(MET.coefficient_diagnostics(pr))

            for fam in ("kappa", "dlog", "mag", "op"):
                for b in MET.compute_bins(pr, fam):
                    bin_rows.append(
                        {
                            "run_id": jid,
                            "phase": cfg.get("phase", ""),
                            "hidden_layers": run_common["hidden_layers"],
                            "seed": seed_val,
                            "testset": "T_main",
                            "family": fam,
                            **b,
                        }
                    )

        if "T_legacy" in test_set_data:
            td = test_set_data["T_legacy"]
            sc_l, _ = MET.compute_metrics(td["inputs"], td["preds"][i], td["targets"])
            row["legacy_within5"] = sc_l["within5"]
            row["legacy_within1"] = sc_l["within1"]
            row["legacy_n_nonzero"] = sc_l["n_nonzero"]

        if "T_cancel" in test_set_data:
            td = test_set_data["T_cancel"]
            sc_c, pr_c = MET.compute_metrics(
                td["inputs"], td["preds"][i], td["targets"]
            )
            row["cancel_within5"] = sc_c["within5"]
            row["cancel_within1"] = sc_c["within1"]
            for b in MET.compute_bins(pr_c, "kappa"):
                bin_rows.append(
                    {
                        "run_id": jid,
                        "phase": cfg.get("phase", ""),
                        "hidden_layers": run_common["hidden_layers"],
                        "seed": seed_val,
                        "testset": "T_cancel",
                        "family": "kappa",
                        **b,
                    }
                )

        if "T_fresh" in test_set_data:
            td = test_set_data["T_fresh"]
            sc_f, _ = MET.compute_metrics(td["inputs"], td["preds"][i], td["targets"])
            row["fresh_within5"] = sc_f["within5"]
            row["fresh_within1"] = sc_f["within1"]
            row["fresh_n_nonzero"] = sc_f["n_nonzero"]
            for op in ("+", "-", "*", "/"):
                row[f"fresh_op_{op}_within5"] = sc_f.get(f"op_{op}_within5", np.nan)

        run_rows.append(row)

    curve_rows = [
        {
            "run_id": jid,
            "phase": cfg.get("phase", ""),
            "hidden_layers": run_common["hidden_layers"],
            "step": s,
            "ema_loss": float(
                np.mean([x for x in l if not np.isnan(x)]) if l else np.nan
            ),
            "test_within5": w5,
        }
        for (s, l, w5) in result["curves"]
    ]

    return {"runs": run_rows, "bins": bin_rows, "curves": curve_rows}


# --------------------------------------------------------------------------
# Worker (spawn-safe — loads test sets from cache, does not receive them)
# --------------------------------------------------------------------------


def worker(worker_id, job_q, device, results_dir, test_sets_path):
    torch.set_num_threads(1)
    os.makedirs(results_dir, exist_ok=True)
    runs_path = os.path.join(results_dir, f"runs_w{worker_id}.csv")
    bins_path = os.path.join(results_dir, f"bins_w{worker_id}.csv")
    curves_path = os.path.join(results_dir, f"curves_w{worker_id}.csv")
    done_path = os.path.join(results_dir, "done.jsonl")

    test_sets = torch.load(test_sets_path, map_location="cpu")

    while True:
        job = job_q.get()
        if job is None:
            break
        cfg, jid = job
        print(
            f"[w{worker_id}] {jid} {cfg.get('phase', '?')} "
            f"{'x'.join(str(x) for x in cfg['hidden_layers'])} "
            f"lr={cfg['lr']} bs={cfg['batch_size']} n={cfg['total_steps']}",
            flush=True,
        )
        t0 = time.time()
        try:
            out = run_one(cfg, jid, device, test_sets)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(cfg["seeds"]) > 1:
                cfg2 = dict(cfg)
                cfg2["seeds"] = cfg["seeds"][: len(cfg["seeds"]) // 2]
                try:
                    out = run_one(cfg2, jid, device, test_sets)
                except Exception:
                    torch.cuda.empty_cache()
                    _log_failure(worker_id, jid, cfg, traceback.format_exc())
                    continue
            else:
                _log_failure(worker_id, jid, cfg, traceback.format_exc())
                continue
        except Exception:
            _log_failure(worker_id, jid, cfg, traceback.format_exc())
            continue

        C.append_rows(runs_path, out["runs"], C.RUN_COLUMNS)
        C.append_rows(bins_path, out["bins"], C.BIN_COLUMNS)
        C.append_rows(curves_path, out["curves"], C.CURVE_COLUMNS)
        for p in (runs_path, bins_path, curves_path):
            if os.path.exists(p):
                with open(p, "rb") as f:
                    os.fsync(f.fileno())

        with open(done_path, "a") as f:
            f.write(
                json.dumps({"job_id": jid, "cfg": cfg, "elapsed": time.time() - t0})
                + "\n"
            )
            f.flush()
            os.fsync(f.fileno())

        print(f"[w{worker_id}] {jid} done in {time.time() - t0:.1f}s", flush=True)


def _log_failure(worker_id, jid, cfg, tb):
    with open(os.path.join(RESULTS_DIR, "failures.log"), "a") as f:
        f.write(f"=== {jid} (w{worker_id}) at {time.time()} ===\n")
        f.write(f"config: {json.dumps(cfg, default=str)}\n")
        f.write(tb + "\n")


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_calibrate(args):
    # Build caches so spawned workers don't race to create them
    make_test_sets(DEFAULT_DEVICE)
    get_stats("online")

    # Warm-up (1 config) to remove first-launch overhead from the numbers
    print("[calibrate] warm-up …")
    warmup_cfg = {
        "hidden_layers": [64, 64],
        "lr": 1e-3,
        "batch_size": 64,
        "total_steps": 50,
        "mode": "online",
        "p_cancel": 0.0,
        "seeds": [42],
        "activation": "relu",
        "loss": "mse",
        "layer_norm": False,
        "phase": "cal",
    }
    stats = get_stats("online")
    sampler = T.OnlineSampler(warmup_cfg["seeds"], 64, 0.0, device=DEFAULT_DEVICE)
    model = M.BatchedMLP(
        D.INPUT_SIZE, D.OUTPUT_SIZE, [64, 64], 1, [42], device=DEFAULT_DEVICE
    )
    T.train_batched(model, sampler, stats, warmup_cfg, DEFAULT_DEVICE, log_every=10_000)

    results = []
    for w in (32, 128, 512):
        for d in (1, 3, 6):
            for bs in (64, 256, 2048):
                for S in (1, 4):
                    cfg = {
                        "hidden_layers": [w] * d,
                        "lr": 1e-3,
                        "batch_size": bs,
                        "total_steps": 300,
                        "mode": "online",
                        "p_cancel": 0.0,
                        "seeds": list(range(42, 42 + S)),
                        "activation": "relu",
                        "loss": "mse",
                        "layer_norm": False,
                        "phase": "cal",
                    }
                    sampler = T.OnlineSampler(
                        cfg["seeds"], bs, 0.0, device=DEFAULT_DEVICE
                    )
                    model = M.BatchedMLP(
                        D.INPUT_SIZE,
                        D.OUTPUT_SIZE,
                        [w] * d,
                        S,
                        cfg["seeds"],
                        device=DEFAULT_DEVICE,
                    )
                    r = T.train_batched(
                        model, sampler, stats, cfg, DEFAULT_DEVICE, log_every=10_000
                    )
                    rate = r["steps"] / max(r["wall_train_s"], 1e-9)
                    results.append(
                        {"width": w, "depth": d, "bs": bs, "S": S, "steps_per_s": rate}
                    )
                    print(f"  w={w} d={d} bs={bs} S={S}: {rate:.0f} steps/s")

    with open(os.path.join(RESULTS_DIR, "calibration.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Note worker scaling — the reviewer flagged that calibration had no
    # 1–4 worker test.  Run a quick per-worker sweep on one config.
    print("\n[calibrate] worker-scaling probe (single 128^3@bs256@S=4, 200 steps):")
    probe_cfg = {
        "hidden_layers": [128, 128, 128],
        "lr": 1e-3,
        "batch_size": 256,
        "total_steps": 200,
        "mode": "online",
        "p_cancel": 0.0,
        "seeds": [42, 43, 44, 45],
        "activation": "relu",
        "loss": "mse",
        "layer_norm": False,
        "phase": "cal",
    }
    _probe_worker_scaling(probe_cfg, stats)

    # CUDA-graph decision
    ts_128 = [
        r["steps_per_s"]
        for r in results
        if r["width"] == 128 and r["depth"] == 3 and r["bs"] == 256 and r["S"] == 4
    ]
    if ts_128 and ts_128[0] < 1500:
        print(
            f"[calibrate] 128^3@bs256@S=4 = {ts_128[0]:.0f} steps/s < 1500 — "
            f"CUDA graph would help (not implemented)."
        )
    _write_env(extra={"cudagraph_recommended": bool(ts_128 and ts_128[0] < 1500)})


def _probe_online_worker(job_q, out_q, device):
    """Module-level worker for the calibrate scaling probe.

    MUST be module-level: the spawn start method pickles the target callable, and
    a closure defined inside _probe_worker_scaling cannot be pickled
    (AttributeError: Can't get local object ...). This crashed calibrate on every
    CUDA machine; it never showed up on CPU because the probe is CUDA-gated.
    """
    torch.set_num_threads(1)
    total = 0.0
    while True:
        item = job_q.get()
        if item is None:
            break
        c, stats = item
        sampler = T.OnlineSampler(c["seeds"], c["batch_size"], 0.0, device=device)
        model = M.BatchedMLP(
            D.INPUT_SIZE,
            D.OUTPUT_SIZE,
            c["hidden_layers"],
            len(c["seeds"]),
            c["seeds"],
            device=device,
        )
        r = T.train_batched(model, sampler, stats, c, device, log_every=10_000)
        total += c["total_steps"] / max(r["wall_train_s"], 1e-9)
    out_q.put(total)


def _probe_worker_scaling(cfg, stats):
    """How much does aggregate throughput scale from 1 to 4 workers?"""
    device = DEFAULT_DEVICE

    def one_run():
        sampler = T.OnlineSampler(cfg["seeds"], cfg["batch_size"], 0.0, device=device)
        model = M.BatchedMLP(
            D.INPUT_SIZE,
            D.OUTPUT_SIZE,
            cfg["hidden_layers"],
            len(cfg["seeds"]),
            cfg["seeds"],
            device=device,
        )
        r = T.train_batched(model, sampler, stats, cfg, device, log_every=10_000)
        return cfg["total_steps"] / max(r["wall_train_s"], 1e-9)

    single = one_run()
    print(f"  1 worker: {single:.0f} steps/s")

    if torch.cuda.is_available():
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        out_q = ctx.Queue()
        # stats travels with each job so the child never relies on module state.
        for _ in range(4):
            q.put((cfg, stats))
        for _ in range(4):
            q.put(None)

        procs = [
            ctx.Process(target=_probe_online_worker, args=(q, out_q, device))
            for _ in range(4)
        ]
        t0 = time.time()
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        wall = time.time() - t0
        # Not exactly throughput (sum of per-job rates), but tells you if 4x
        # workers is worth it (should be ~2-3x on a single GPU, not 4x).
        agg = 0.0
        while not out_q.empty():
            agg += out_q.get()
        print(f"  4 workers wall={wall:.1f}s  aggregate={agg:.0f} steps/s")


def _plan_path(phases):
    return os.path.join(RESULTS_DIR, f"plan_{'-'.join(sorted(phases))}.json")


def cmd_plan(args):
    recipe = {}
    recipe_path = os.path.join(RESULTS_DIR, "recipe.json")
    if os.path.exists(recipe_path):
        with open(recipe_path) as f:
            recipe = json.load(f)
    merged_runs = os.path.join(RESULTS_DIR, "merged_runs.csv")
    runs_csv = merged_runs if os.path.exists(merged_runs) else None

    all_cfgs = []
    for ph in args.phases:
        builder = P.PHASE_BUILDERS.get(ph)
        if builder is None:
            print(f"[plan] unknown phase {ph}")
            continue
        cfgs = [scale_cfg(c, args.steps_scale) for c in builder(recipe, runs_csv)]
        for c in cfgs:
            c["phase"] = ph
        all_cfgs.extend(cfgs)
        print(f"[plan] phase {ph}: {len(cfgs)} jobs")

    payload = [{"job_id": job_id(c), "config": {**c, "job_id": None}} for c in all_cfgs]
    for p in payload:
        p["config"].pop("job_id", None)  # never leave it in the config

    path = _plan_path(args.phases)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[plan] total: {len(payload)} jobs → {path}")


def _load_done_ids():
    done = set()
    for path in glob.glob(os.path.join(RESULTS_DIR, "shards", "done.jsonl")):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["job_id"])
                except Exception:
                    pass
    return done


def _est_seconds_factory():
    """Fit t_step ≈ t0 + k·flops from calibration; fall back to a flat 30s."""
    if not os.path.exists(os.path.join(RESULTS_DIR, "calibration.json")):
        return lambda cfg: 30.0
    with open(os.path.join(RESULTS_DIR, "calibration.json")) as f:
        calib = json.load(f)
    if len(calib) < 2:
        return lambda cfg: 30.0

    X, y = [], []
    for r in calib:
        w, d, bs, S = r["width"], r["depth"], r["bs"], r["S"]
        n_params = 10 * w + (d - 1) * w * w + 3 * w + w
        flops = 6 * n_params * bs * S
        t_step = 1.0 / max(r["steps_per_s"], 1e-9)
        X.append([1.0, flops])
        y.append(t_step)
    X, y = np.array(X), np.array(y)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    t0, k = float(coef[0]), float(coef[1])

    def est(cfg):
        w = cfg["hidden_layers"][0]
        d = len(cfg["hidden_layers"])
        bs = cfg["batch_size"]
        S = len(cfg["seeds"])
        n_params = 10 * w + (d - 1) * w * w + 3 * w + w
        flops = 6 * n_params * bs * S
        t_step = max(t0 + k * flops, 1e-6)
        return cfg["total_steps"] * t_step

    return est


def cmd_run(args):
    # Build caches in parent so spawned workers never race on them
    test_sets_path = _test_sets_path()
    if not os.path.exists(test_sets_path):
        make_test_sets(DEFAULT_DEVICE)
    get_stats("online")  # ensure cache exists

    # Env.json in parent — safe under spawn
    _write_env()

    if args.plan:
        plan_paths = [args.plan]
    else:
        plan_paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "plan_*.json")))
    if not plan_paths:
        print("[run] no plan files found")
        return

    done = _load_done_ids()
    todo = []
    for pp in plan_paths:
        with open(pp) as f:
            for item in json.load(f):
                if item["job_id"] in done:
                    continue
                item["config"].pop("job_id", None)
                todo.append(item)

    # --phases filter
    if args.phases:
        todo = [t for t in todo if t["config"].get("phase") in args.phases]

    # --steps-scale on legacy is a no-op (see scale_cfg), but warn if the plan
    # was built with a different scale
    print(f"[run] {len(todo)} jobs to run.")

    # Pre-compute legacy stats for each dataset_size that appears
    for t in todo:
        c = t["config"]
        if c["mode"] == "legacy":
            get_stats("legacy", n_rows=c["dataset_size"], legacy_csv=TRAIN_LEGACY_CSV)

    # Deadline filter — only applies if phase 6 is in THIS plan
    est = _est_seconds_factory()

    def is_p6(cfg):
        return str(cfg.get("phase", "")).startswith("6")

    if args.deadline_hours:
        p6_jobs = [t for t in todo if is_p6(t["config"])]
        if not p6_jobs:
            print("[run] deadline guard skipped (phase 6 not in this plan)")
        else:
            p6_est = sum(est(t["config"]) for t in p6_jobs)
            # assume imperfect scaling — cap effective parallelism at 2.5
            budget = args.deadline_hours * 3600 * min(args.workers, 2.5)
            kept, spent = list(p6_jobs), p6_est
            for t in todo:
                if is_p6(t["config"]):
                    continue
                e = est(t["config"])
                if budget - spent - e > 1.2 * p6_est:
                    kept.append(t)
                    spent += e
                else:
                    print(f"[run] skip {t['job_id']} (budget)")
            todo = kept
            print(
                f"[run] after deadline filter: {len(todo)} jobs; "
                f"p6_est={p6_est:.0f}s, budget={budget:.0f}s"
            )

    def order(cfg):
        ph = str(cfg.get("phase", ""))
        if ph.startswith("6"):
            return 99
        try:
            return int(ph.rstrip("abc"))
        except ValueError:
            return 50

    todo.sort(key=lambda t: order(t["config"]))

    ctx = mp.get_context("spawn")  # FIX: spawn, never fork
    job_q = ctx.Queue()
    for t in todo:
        job_q.put((t["config"], t["job_id"]))
    for _ in range(args.workers):
        job_q.put(None)

    procs = [
        ctx.Process(
            target=worker,
                args=(wid, job_q, DEFAULT_DEVICE, os.path.join(RESULTS_DIR, "shards"), test_sets_path),
        )
        for wid in range(args.workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


def _write_env(extra=None):
    env = {
        "harness_version": HARNESS_VERSION,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        ),
        "device": DEFAULT_DEVICE,
        "timestamp": time.time(),
        "tf32_disabled": True,
        "data_signature": C.data_signature(),
    }
    if extra:
        env.update(extra)
    with open(os.path.join(RESULTS_DIR, "env.json"), "w") as f:
        json.dump(env, f, indent=2)


def cmd_merge(args):
    import pandas as pd

    for name, cols in (
        ("runs", C.RUN_COLUMNS),
        ("bins", C.BIN_COLUMNS),
        ("curves", C.CURVE_COLUMNS),
    ):
        frames = []
        for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "shards", f"{name}_w*.csv"))):
            try:
                frames.append(pd.read_csv(p))
            except pd.errors.EmptyDataError:
                continue
        if not frames:
            continue
        merged = pd.concat(frames, ignore_index=True)
        if name == "runs":
            merged = merged.drop_duplicates(subset=["config_hash", "seed"], keep="last")
        elif name == "bins":
            merged = merged.drop_duplicates(
                subset=["run_id", "seed", "testset", "family", "bin"], keep="last"
            )
        elif name == "curves":
            merged = merged.drop_duplicates(subset=["run_id", "step"], keep="last")
        out = os.path.join(RESULTS_DIR, f"merged_{name}.csv")
        merged.to_csv(out, index=False)
        print(f"[merge] {out}  ({len(merged)} rows after dedupe)")


def cmd_resolve_recipe(args):
    recipe = P.resolve_recipe(
        os.path.join(RESULTS_DIR, "merged_runs.csv"),
        os.path.join(RESULTS_DIR, "recipe.json"),
        phase_filter=args.phase,
    )
    print(f"[recipe] wrote recipe.json:\n{json.dumps(recipe, indent=2)}")


def cmd_check_gate(args):
    """Compare Phase 0c against published old within5, on T_legacy only."""
    import pandas as pd

    if not os.path.exists(os.path.join(RESULTS_DIR, "merged_runs.csv")):
        print("[gate] merged_runs.csv missing — run phases 0c first")
        sys.exit(2)
    df = pd.read_csv(os.path.join(RESULTS_DIR, "merged_runs.csv"))
    df = df[df["phase"] == "0c"]
    # Use legacy_within5 — old numbers were measured on test_fixed.csv
    expected = [
        ("128x128x128", 1e-3, 256, 0.846, 0.03),
        ("128x128", 3e-3, 128, 0.985, 0.005),
        ("512x512x512", 1e-3, 256, 0.993, 0.005),
    ]
    ok = True
    for hl, lr, bs, exp, tol in expected:
        sub = df[
            (df["hidden_layers"] == hl)
            & (np.isclose(df["lr"], lr))
            & (df["batch_size"] == bs)
        ]
        if sub.empty:
            print(f"[gate] MISSING {hl} lr={lr} bs={bs}")
            ok = False
            continue
        got = float(sub["legacy_within5"].mean())
        status = "PASS" if abs(got - exp) <= tol else "FAIL"
        if status == "FAIL":
            ok = False
        print(
            f"[gate] {status} {hl} lr={lr}: "
            f"legacy_within5={got:.4f}, expected {exp} ± {tol}"
        )
    sys.exit(0 if ok else 1)


def cmd_analyze(args):
    import analyze

    analyze.main()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate")

    p = sub.add_parser("plan")
    p.add_argument("--phases", nargs="+", default=list(P.PHASE_BUILDERS))
    p.add_argument("--steps-scale", type=float, default=1.0)

    p = sub.add_parser("run")
    p.add_argument("--plan", type=str, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--deadline-hours", type=float, default=None)
    p.add_argument("--steps-scale", type=float, default=1.0)
    p.add_argument("--phases", nargs="+", default=None)

    p = sub.add_parser("merge")
    p.add_argument("--workers", type=int, default=None)  # kept for compat

    p = sub.add_parser("resolve-recipe")
    p.add_argument("--phase", type=str, default="1c")

    sub.add_parser("check-gate")
    sub.add_parser("analyze")

    args = parser.parse_args()
    {
        "calibrate": cmd_calibrate,
        "plan": cmd_plan,
        "run": cmd_run,
        "merge": cmd_merge,
        "resolve-recipe": cmd_resolve_recipe,
        "check-gate": cmd_check_gate,
        "analyze": cmd_analyze,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
