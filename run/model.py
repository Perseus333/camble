"""Batched-seed MLP.

Bugs fixed:
  * init threads one Generator per seed through all layers, matching
    nn.Linear's sequential construction from a global RNG. Previously a fresh
    generator was created per layer, so same-shape layers got identical W.
  * LayerNorm affine is per-seed [S, 1, h].
"""

import math
import torch
from torch import nn


class BatchedLinear(nn.Module):
    def __init__(
        self, in_features, out_features, n_seeds, seed_generators, device="cpu"
    ):
        super().__init__()
        W = torch.empty(n_seeds, in_features, out_features)
        b = torch.empty(n_seeds, out_features)
        bound = 1.0 / math.sqrt(in_features)
        for s in range(n_seeds):
            # draw from the SAME per-seed generator every layer, so successive
            # layers do not share an init matrix
            w = torch.empty(out_features, in_features)
            w.uniform_(-bound, bound, generator=seed_generators[s])
            bb = torch.empty(out_features)
            bb.uniform_(-bound, bound, generator=seed_generators[s])
            W[s] = w.T.contiguous()
            b[s] = bb
        self.W = nn.Parameter(W.to(device))
        self.b = nn.Parameter(b.to(device))

    def forward(self, x):
        b_exp = self.b.unsqueeze(1).expand(-1, x.size(1), -1).contiguous()
        return torch.baddbmm(b_exp, x, self.W)


class BatchedLayerNorm(nn.Module):
    """Per-seed LayerNorm — independent affine per seed."""

    def __init__(self, h, n_seeds, device="cpu", eps=1e-5):
        super().__init__()
        self.eps = eps
        self.W = nn.Parameter(torch.ones(n_seeds, 1, h, device=device))
        self.b = nn.Parameter(torch.zeros(n_seeds, 1, h, device=device))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        normed = (x - mean) * torch.rsqrt(var + self.eps)
        return normed * self.W + self.b


class BatchedMLP(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        hidden_sizes,
        n_seeds,
        seed_list,
        activation="relu",
        layer_norm=False,
        device="cpu",
    ):
        super().__init__()
        self.activation_name = activation
        self.use_ln = layer_norm
        # One Generator per seed, threaded through every layer — matches
        # nn.Linear with torch.manual_seed(seed) and sequential construction.
        gens = [torch.Generator(device="cpu").manual_seed(int(s)) for s in seed_list]

        self.layers = nn.ModuleList()
        self.lns = nn.ModuleList()
        prev = input_size
        for h in hidden_sizes:
            self.layers.append(BatchedLinear(prev, h, n_seeds, gens, device))
            self.lns.append(
                BatchedLayerNorm(h, n_seeds, device) if layer_norm else None
            )
            prev = h
        self.out = BatchedLinear(prev, output_size, n_seeds, gens, device)

    def _act(self, x):
        if self.activation_name == "relu":
            return torch.relu(x)
        if self.activation_name == "silu":
            return torch.nn.functional.silu(x)
        if self.activation_name == "gelu":
            return torch.nn.functional.gelu(x)
        raise ValueError(self.activation_name)

    def forward(self, x):
        for layer, ln in zip(self.layers, self.lns):
            x = layer(x)
            if ln is not None:
                x = ln(x)
            x = self._act(x)
        return self.out(x)
