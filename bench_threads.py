"""Interleaved thread-count benchmark for the 32x32x32 MLP at bs64.

Runs each thread setting repeatedly in round-robin so that drift in machine
load (this host has been at load ~11) affects every setting roughly equally.
Reports best and median rather than a single sample, because single samples
on a contended box are worthless.
"""

import statistics
import time

import torch

torch.set_num_interop_threads(1)
from model import CalculatorMLP


def measure(n_threads, reps, n_steps):
    torch.set_num_threads(n_threads)
    torch.manual_seed(0)
    model = CalculatorMLP(10, 3, (32, 32, 32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    x = torch.randn(64, 10)
    y = torch.randn(64, 3)
    for _ in range(200):  # warmup
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    rates = []
    for _ in range(reps):
        t0 = time.time()
        for _ in range(n_steps):
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        rates.append(n_steps / (time.time() - t0))
    return rates


def main():
    settings = [1, 2, 4, 12]
    results = {s: [] for s in settings}
    for _ in range(4):  # rounds, interleaved
        for s in settings:
            results[s].extend(measure(s, reps=2, n_steps=600))

    print(f"  {'threads':>7} {'best':>8} {'median':>8}   samples")
    for s in settings:
        v = results[s]
        print(f"  {s:>7} {max(v):8.0f} {statistics.median(v):8.0f}   "
              f"{[round(z) for z in v]}")


if __name__ == "__main__":
    main()
