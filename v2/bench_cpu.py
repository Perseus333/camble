"""CPU scaling benchmark: how does aggregate throughput scale with N parallel jobs?

Uses the spawn start method deliberately. Bare mp.Process on Linux defaults to
fork; forking after torch has initialised its thread pools hangs in the child
(this is what made an earlier version of this test appear to do nothing).

Run:  python bench_cpu.py [--steps 60] [--jobs 1 2 4 6 8] [--width 128] [--depth 3] [--seeds 1]
"""

import argparse
import multiprocessing as mp
import os
import time

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

def _worker(job_id, steps, out_q, hl, bs, S, seeds):
    """One training job, single-threaded. Module-level so spawn can pickle it.

    Every parameter is passed explicitly: under spawn the child re-imports this
    module, so parent-side module globals are NOT visible here.
    """
    torch.set_num_threads(1)
    try:
        import data as D
        import model as M
        import training as T

        seeds = list(seeds)
        stats = {"mu_in": 0.0, "sigma_in": 1.0, "mu_out": 0.0, "sigma_out": 1.0}
        cfg = {
            "lr": 1e-3,
            "total_steps": steps,
            "warmup": max(5, steps // 10),
            "seeds": list(seeds),
            "mode": "online",
            "loss": "mse",
        }
        m = M.BatchedMLP(10, 3, list(hl), S, seeds, device="cpu")
        s = T.OnlineSampler(seeds, bs, 0.0, device="cpu", buffer_steps=20)
        T.train_batched(m, s, stats, cfg, "cpu")  # warm up caches/kernels
        t0 = time.time()
        T.train_batched(m, s, stats, cfg, "cpu")
        out_q.put((job_id, steps / max(time.time() - t0, 1e-9)))
    except Exception as e:  # never let a child hang the parent
        out_q.put((job_id, 0.0))
        print(f"  [worker {job_id}] FAILED: {type(e).__name__}: {e}", flush=True)


def bench(n_jobs, steps, hl, bs, S, seeds, timeout=600):
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(i, steps, out_q, list(hl), bs, S, list(seeds)))
        for i in range(n_jobs)
    ]
    t0 = time.time()
    for p in procs:
        p.start()
    got = []
    deadline = time.time() + timeout
    while len(got) < n_jobs and time.time() < deadline:
        try:
            got.append(out_q.get(timeout=1.0))
        except Exception:
            if not any(p.is_alive() for p in procs):
                break
    for p in procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
    wall = time.time() - t0
    rates = [r for _, r in got if r > 0]
    agg = sum(rates)
    return agg, wall, len(rates), len(procs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--jobs", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()

    hl = [a.width] * a.depth
    seed_list = list(range(42, 42 + a.seeds))

    print(f"arch={hl} bs={a.batch} S={a.seeds} steps/job={a.steps}")
    print(f"cpus available: {os.cpu_count()}")
    print()
    base = None
    for n in a.jobs:
        agg, wall, ok, total = bench(n, a.steps, hl, a.batch, a.seeds, seed_list, a.timeout)
        if base is None and ok:
            base = agg
        eff = (agg / base / n) if base else 0.0
        note = "" if ok == total else f"  <-- only {ok}/{total} workers returned!"
        print(
            f"  {n:2d} jobs: aggregate {agg:7.1f} steps/s  "
            f"speedup {agg/base if base else 0:4.2f}x  "
            f"per-job {agg/max(ok,1):6.1f}  efficiency {eff*100:5.1f}%{note}"
        )


if __name__ == "__main__":
    main()
