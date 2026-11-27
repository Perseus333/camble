"""Training loop and samplers.

Fixes:
  * divergence checked every 500 steps, not every step (no per-step sync)
  * EMA initialised to the first batch loss (first curve point is meaningful)
  * legacy LR schedule stepped per-epoch
"""

import math
import time

import torch
from torch import nn

import data as D


class OnlineSampler:
    def __init__(self, seeds, batch_size, p_cancel, device="cpu", buffer_steps=100):
        self.seeds = list(seeds)
        self.S = len(seeds)
        self.bs = batch_size
        self.p_cancel = p_cancel
        self.device = device
        self.buffer_steps = buffer_steps
        self.gens = D.make_generators(seeds, device=device)
        self._inp = None
        self._tgt = None
        self.i = 0

    def _refill(self):
        n = self.bs * self.buffer_steps
        self._inp, self._tgt, _, _ = D.sample_batch_persistent(
            self.gens, n, device=self.device, p_cancel=self.p_cancel
        )
        self.i = 0

    def sample(self):
        if self._inp is None or self.i >= self.buffer_steps:
            self._refill()
        s = slice(self.i * self.bs, (self.i + 1) * self.bs)
        inp, tgt = self._inp[:, s, :], self._tgt[:, s, :]
        self.i += 1
        return inp, tgt


class PoolSampler:
    def __init__(self, pool_inputs, pool_targets, batch_size, seed):
        self.inp = pool_inputs
        self.tgt = pool_targets
        self.S = pool_inputs.size(0)
        self.N = pool_inputs.size(1)
        self.bs = batch_size
        self.iters_per_epoch = self.N // self.bs
        self.g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.perm = self._new_perm()
        self.step = 0

    def _new_perm(self):
        return torch.stack(
            [torch.randperm(self.N, generator=self.g) for _ in range(self.S)]
        )

    def sample(self):
        within = self.step % self.iters_per_epoch
        if within == 0 and self.step > 0:
            self.perm = self._new_perm()
        idx = self.perm[:, within * self.bs : (within + 1) * self.bs]
        self.step += 1
        inp = torch.gather(
            self.inp, 1, idx.unsqueeze(-1).expand(-1, -1, self.inp.size(-1))
        )
        tgt = torch.gather(
            self.tgt, 1, idx.unsqueeze(-1).expand(-1, -1, self.tgt.size(-1))
        )
        return inp, tgt


class LegacySampler:
    def __init__(self, csv_path, n_rows, seeds, batch_size):
        import numpy as np

        raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32, max_rows=n_rows)
        self.inp = torch.from_numpy(raw[:, : D.INPUT_SIZE]).contiguous()
        self.tgt = torch.from_numpy(
            raw[:, D.INPUT_SIZE : D.INPUT_SIZE + D.OUTPUT_SIZE]
        ).contiguous()
        self.N = self.inp.size(0)
        self.S = len(seeds)
        self.bs = batch_size
        self.iters_per_epoch = max(1, self.N // self.bs)
        self.gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        self.perms = self._new_perms()
        self.step = 0

    def _new_perms(self):
        return [torch.randperm(self.N, generator=g) for g in self.gens]

    def sample(self):
        within = self.step % self.iters_per_epoch
        if within == 0 and self.step > 0:
            self.perms = self._new_perms()
        idx = torch.stack(
            [p[within * self.bs : (within + 1) * self.bs] for p in self.perms]
        )
        self.step += 1
        return self.inp[idx], self.tgt[idx]


def compute_lr(step, cfg, sampler):
    mode = cfg.get("mode", "online")
    eta_min = 1e-5
    if mode == "legacy":
        epoch = step // max(1, sampler.iters_per_epoch)
        T_max = cfg["epochs"]
        return (
            eta_min
            + (cfg["lr"] - eta_min) * (1 + math.cos(math.pi * epoch / T_max)) / 2
        )
    total = int(cfg["total_steps"])
    warmup = int(cfg.get("warmup", 500))
    if step < warmup:
        return cfg["lr"] * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return eta_min + 0.5 * (cfg["lr"] - eta_min) * (1 + math.cos(math.pi * p))


def make_loss(name):
    if name == "mse":
        return lambda pred, tgt: ((pred - tgt) ** 2).mean(dim=(1, 2))
    if name == "l1":
        return lambda pred, tgt: (pred - tgt).abs().mean(dim=(1, 2))
    if name == "huber":
        h = nn.HuberLoss(reduction="none", delta=1.0)
        return lambda pred, tgt: h(pred, tgt).mean(dim=(1, 2))
    raise ValueError(name)


def train_batched(
    model,
    sampler,
    stats,
    cfg,
    device,
    curve_points=(),
    curve_eval_fn=None,
    log_every=500,
    divergence_check_every=500,
):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        fused=(torch.cuda.is_available() and str(device) != "cpu"),
    )
    loss_fn = make_loss(cfg.get("loss", "mse"))
    total = int(cfg["total_steps"])
    S = len(cfg["seeds"])

    ema_decay = 0.99
    ema = None
    diverged = torch.zeros(S, dtype=torch.bool, device=device)
    curves = []
    t0 = time.time()

    for step in range(total):
        lr = compute_lr(step, cfg, sampler)
        for g in optimizer.param_groups:
            g["lr"] = lr

        inp, tgt = sampler.sample()
        inp = D.standardize_inputs(inp.to(device), stats)
        tgt = D.standardize_targets(tgt.to(device), stats)

        pred = model(inp)
        per_seed = loss_fn(pred, tgt)
        finite = torch.isfinite(per_seed)
        diverged = diverged | (~finite)
        valid = ~diverged
        safe = torch.where(valid, per_seed, torch.zeros_like(per_seed))
        loss = safe.sum()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            if ema is None:
                ema = safe.detach().clone()
            else:
                ema = ema_decay * ema + (1 - ema_decay) * safe.detach()

        if step in curve_points and curve_eval_fn is not None:
            with torch.no_grad():
                w5 = curve_eval_fn(model)
            curves.append((step, ema.detach().cpu().tolist(), w5))

        # Move the divergence sync OFF the per-step critical path.
        if (step + 1) % divergence_check_every == 0 or step == total - 1:
            if bool(diverged.all()):
                break

    wall = time.time() - t0
    div_list = diverged.cpu().tolist()
    ema_list = ema.cpu().tolist() if ema is not None else [float("nan")] * S
    final_per_seed = [float("nan") if d else e for d, e in zip(div_list, ema_list)]
    finite_finals = [f for f in final_per_seed if not math.isnan(f)]
    mean_loss = (
        sum(finite_finals) / len(finite_finals) if finite_finals else float("nan")
    )

    return {
        "wall_train_s": wall,
        "final_loss": mean_loss,
        "final_per_seed": final_per_seed,
        "diverged_per_seed": div_list,
        "steps": total,
        "curves": curves,
    }


@torch.no_grad()
def evaluate_all_seeds(model, inputs, targets, stats, device, batch_size=4096):
    was_training = model.training
    model.eval()
    S = model.layers[0].W.size(0)
    N = inputs.size(0)
    preds = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        inp = inputs[start:end].to(device)
        inp = (
            D.standardize_inputs(inp, stats).unsqueeze(0).expand(S, -1, -1).contiguous()
        )
        out = model(inp)
        out = D.unstandardize_output(out, stats).cpu()
        preds.append(out)
    if was_training:
        model.train()
    return torch.cat(preds, dim=1)
