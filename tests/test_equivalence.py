"""Seed 0 of S=2 matches S=1 with the same seed.  Now also checks that
consecutive buffers differ (so the equivalence test doesn't pass while
online mode is stuck on a repeating buffer)."""

import os
import sys

import numpy as np
import torch

# Modules under test live in run/.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(REPO_ROOT, "run")
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

import data as D
import model as M
import training as T

DEVICE = "cpu"


def _build(S, seeds):
    cfg = {
        "hidden_layers": [32, 32],
        "lr": 1e-3,
        "batch_size": 64,
        "total_steps": 40,
        "mode": "online",
        "p_cancel": 0.0,
        "activation": "relu",
        "loss": "mse",
        "layer_norm": False,
        "seeds": seeds,
    }
    stats = {"mu_in": 0.0, "sigma_in": 1.0, "mu_out": 0.0, "sigma_out": 1.0}
    model = M.BatchedMLP(
        D.INPUT_SIZE,
        D.OUTPUT_SIZE,
        cfg["hidden_layers"],
        n_seeds=S,
        seed_list=seeds,
        device=DEVICE,
    )
    sampler = T.OnlineSampler(seeds, cfg["batch_size"], 0.0, device=DEVICE)
    return model, sampler, stats, cfg


def _seed0_output(model):
    S = model.layers[0].W.size(0)
    probe = torch.zeros(1, 8, D.INPUT_SIZE)
    torch.manual_seed(0)
    probe.normal_()
    probe = probe.expand(S, -1, -1).contiguous()
    with torch.no_grad():
        out = model(probe)
    return out[0]  # [8, 3] — FIX: was [0:1]


def test_equivalence():
    m1, s1, st1, cfg1 = _build(1, [42])
    m2, s2, st2, cfg2 = _build(2, [42, 43])

    # Init weights for seed 0 match exactly
    for l1, l2 in zip(m1.layers, m2.layers):
        assert (l1.W - l2.W[0:1]).abs().max().item() < 1e-6
        assert (l1.b - l2.b[0:1]).abs().max().item() < 1e-6

    # Sampler draws match over MULTIPLE buffers (200 > 100 buffer_steps)
    prev = None
    for step in range(200):
        i1, t1 = s1.sample()
        i2, t2 = s2.sample()
        assert (i1[0] - i2[0]).abs().max().item() < 1e-6
        assert (t1[0] - t2[0]).abs().max().item() < 1e-6
        if prev is not None and step % 100 == 0:
            # Each new buffer must differ from the previous — catches the
            # repeating-buffer bug the earlier test missed.
            assert (i1[0] - prev).abs().max().item() > 1e-4, (
                "online sampler returned an identical buffer after refill"
            )
        prev = i1[0].clone()

    # Train and compare seed 0
    T.train_batched(m1, s1, st1, cfg1, DEVICE, log_every=1000)
    T.train_batched(m2, s2, st2, cfg2, DEVICE, log_every=1000)

    o1 = _seed0_output(m1)  # [8, 3]
    o2 = _seed0_output(m2)  # [8, 3]
    diff = (o1 - o2).abs().max().item()
    print(f"[equivalence] max |Δ| seed-0 output: {diff:.3e}")
    assert diff < 1e-4, f"S=1 vs S=2 seed 0 drifted: {diff}"
    print("[equivalence] OK")


if __name__ == "__main__":
    test_equivalence()
