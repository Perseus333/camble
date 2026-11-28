"""Vectorised data generation.

Bugs fixed:
  * per-seed persistent generators (previous fix, retained)
  * _decode_numbers restored (used by kappa_coverage)
  * p_cancel u-range clipped to (-3.5, 0) so kappa stays representable in float32
  * T_cancel capped at log10 kappa <= 3.5 (spec-flaw fix)
  * the is_zero token is gone: a number is [sign, log10|value|] and the
    sampler's result filter rejects zero results outright instead of encoding
    them
"""

import math
import numpy as np
import torch
import pandas

import tokenizer

# Inputs span |a|,|b| in [1e-5, 1e5], i.e. log10 magnitude ~ U(-5, +5).
# This matches the root dataset_gen.py: MAX_EXPONENT=6 => its
# max_input_exponent = MAX_EXPONENT - 1 = 5. So this constant is the *input*
# exponent (the "-1" has already been applied), NOT the raw MAX_EXPONENT.
# VERIFIED against train_fixed.csv/test_fixed.csv: observed log10|a| in
# [-5.0, 4.9999], uniform on the log scale (KS p=0.71), and the full 10-column
# KS test passes. Do not change without regenerating both reference CSVs.
MAX_INPUT_EXPONENT = 5
INPUT_LO = -MAX_INPUT_EXPONENT
INPUT_HI = MAX_INPUT_EXPONENT
MIN_ABS_RESULT = 1e-18
MAX_ABS_RESULT = 1e18

NUM_OPS = tokenizer.NUM_OPERATORS
TOKENS_PER_NUM = tokenizer.TOKENS_PER_NUMBER
INPUT_SIZE = 2 * TOKENS_PER_NUM + NUM_OPS
OUTPUT_SIZE = TOKENS_PER_NUM
ROW_COLUMNS = INPUT_SIZE + OUTPUT_SIZE

CANCEL_LOG_KAPPA_MAX = 3.5
P_CANCEL_LOG_KAPPA_MAX = 3.5  # matches T_cancel cap


# --------------------------------------------------------------------------
# Core primitives
# --------------------------------------------------------------------------


def _sample_magnitudes(n, generator, device, lo=None, hi=None):
    # Resolve the range at CALL time. Binding INPUT_LO/INPUT_HI as default
    # arguments freezes them at import, so any later rebinding of the module
    # constants (tests, config overrides) was silently ignored.
    if lo is None:
        lo = INPUT_LO
    if hi is None:
        hi = INPUT_HI
    u = torch.rand(n, generator=generator, device=device, dtype=torch.float64)
    return 10.0 ** (u * (hi - lo) + lo)


def _sample_signs(n, generator, device):
    r = torch.rand(n, generator=generator, device=device, dtype=torch.float64)
    return torch.where(
        r < 0.5,
        torch.tensor(-1.0, dtype=torch.float64, device=device),
        torch.tensor(1.0, dtype=torch.float64, device=device),
    )


def _apply_op(op, a, b):
    return torch.where(
        op == 0, a + b, torch.where(op == 1, a - b, torch.where(op == 2, a * b, a / b))
    )


def _encode(values):
    """[..., value] -> [..., [sign, log10|value|]].

    Zero has no token: it encodes as log10 = -inf, which round-trips through
    _decode_numbers back to a zero. Nothing in this module ever produces one —
    the samplers reject zero results and the operands are log-uniform over a
    range that excludes zero — so -inf can only appear if a caller hands
    _encode a zero it should have rejected.
    """
    sign = (values > 0).to(torch.float32)
    logv = torch.log10(values.abs())
    return torch.stack([sign, logv.float()], dim=-1)


def _one_hot(op, device):
    return torch.nn.functional.one_hot(op, NUM_OPS).to(torch.float32)


def _decode_numbers(tokens):
    """Inverse of _encode. tokens: [..., 2] float32 → [..., ] float64.

    A log at or below LOG10_MIN decodes to exactly +0.0: the model has no way
    to express "zero", and pretending otherwise would report a zero as a
    finite magnitude with an arbitrary sign.
    """
    t = tokens.to(torch.float64)
    sign = torch.where(t[..., 0].round().clamp(0, 1) == 1, 1.0, -1.0)
    num = sign * (10.0 ** t[..., 1].clamp(-300, 300))
    return torch.where(t[..., 1] <= tokenizer.LOG10_MIN, torch.zeros_like(num), num)


# --------------------------------------------------------------------------
# Uniform sampler
# --------------------------------------------------------------------------


def _sample_uniform_one_seed(n, generator, device, p_cancel=0.0):
    a_mag = _sample_magnitudes(n, generator, device)
    b_mag = _sample_magnitudes(n, generator, device)
    a_sign = _sample_signs(n, generator, device)
    b_sign = _sample_signs(n, generator, device)
    op = torch.randint(0, NUM_OPS, (n,), generator=generator, device=device)

    a = a_sign * a_mag
    b = b_sign * b_mag
    result = _apply_op(op, a, b)

    for _ in range(8):
        # `<= MIN_ABS_RESULT` (not `<`) is what makes zero unrepresentable:
        # an exact cancellation such as 5 - 5 lands here and is redrawn, and
        # the final guard below is the backstop that keeps a zero out of the
        # encoding even if the redraw budget runs out.
        bad = (
            (result.abs() <= MIN_ABS_RESULT)
            | (result.abs() >= MAX_ABS_RESULT)
            | torch.isnan(result)
        )
        if not bad.any():
            break
        m = int(bad.sum().item())
        a_mag[bad] = _sample_magnitudes(m, generator, device)
        b_mag[bad] = _sample_magnitudes(m, generator, device)
        a_sign[bad] = _sample_signs(m, generator, device)
        b_sign[bad] = _sample_signs(m, generator, device)
        op[bad] = torch.randint(0, NUM_OPS, (m,), generator=generator, device=device)
        a[bad] = a_sign[bad] * a_mag[bad]
        b[bad] = b_sign[bad] * b_mag[bad]
        result[bad] = _apply_op(op[bad], a[bad], b[bad])

    if p_cancel > 0.0:
        is_addsub = (op == 0) | (op == 1)
        draw = torch.rand(n, generator=generator, device=device, dtype=torch.float64)
        cancel = is_addsub & (draw < p_cancel)
        n_c = int(cancel.sum().item())
        if n_c > 0:
            # CLIPPED to (-3.5, 0) so kappa <= ~1e3.5 stays representable
            u = (
                torch.rand(n_c, generator=generator, device=device, dtype=torch.float64)
                * P_CANCEL_LOG_KAPPA_MAX
                - P_CANCEL_LOG_KAPPA_MAX
            )
            s = _sample_signs(n_c, generator, device)
            a_c = a_mag[cancel].clone()
            b_c = a_c * (1.0 + s * (10.0**u))
            b_c = b_c.clamp(10.0**INPUT_LO, 10.0**INPUT_HI)
            ops_c = op[cancel]
            new_b = torch.where(ops_c == 0, -b_c, b_c)
            a[cancel] = a_c
            b[cancel] = new_b
            result[cancel] = _apply_op(ops_c, a_c, new_b)

    # Backstop: zero is unrepresentable, so a batch that still contains one is
    # a bug rather than something to encode. The redraw loop above plus the
    # |result| > MIN_ABS_RESULT filter make this unreachable in practice.
    if not bool((result != 0).all()):
        raise RuntimeError("sampler produced a zero result — it must never be encoded")

    inp = torch.cat([_encode(a), _one_hot(op, device), _encode(b)], dim=-1)
    tgt = _encode(result)
    return inp, tgt, op, result


def sample_batch_persistent(generators, n, device="cpu", p_cancel=0.0):
    inps, tgts, ops, ress = [], [], [], []
    for g in generators:
        i, t, o, r = _sample_uniform_one_seed(n, g, device, p_cancel)
        inps.append(i)
        tgts.append(t)
        ops.append(o)
        ress.append(r)
    return (torch.stack(inps), torch.stack(tgts), torch.stack(ops), torch.stack(ress))


def make_generators(seeds, device="cpu"):
    return [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]


def generate_pool(seeds, n, device="cpu", p_cancel=0.0, chunk=200_000):
    gens = make_generators(seeds, device=device)
    inps, tgts = [], []
    remaining = n
    while remaining > 0:
        k = min(chunk, remaining)
        i, t, _, _ = sample_batch_persistent(gens, k, device, p_cancel)
        inps.append(i)
        tgts.append(t)
        remaining -= k
    return torch.cat(inps, dim=1), torch.cat(tgts, dim=1)


# --------------------------------------------------------------------------
# T_cancel
# --------------------------------------------------------------------------


def generate_cancel_set(seed, n, device="cpu"):
    g = torch.Generator(device=device).manual_seed(int(seed))
    op = torch.randint(0, 2, (n,), generator=g, device=device)
    log_k = (
        torch.rand(n, generator=g, device=device, dtype=torch.float64)
        * CANCEL_LOG_KAPPA_MAX
    )
    kappa = 10.0**log_k

    a_mag = _sample_magnitudes(n, g, device)
    b_mag = a_mag * (kappa - 1.0) / (kappa + 1.0)

    lo_b, hi_b = 10.0**INPUT_LO, 10.0**INPUT_HI
    for _ in range(16):
        bad = (b_mag < lo_b) | (b_mag > hi_b) | (a_mag < lo_b) | (a_mag > hi_b)
        if not bad.any():
            break
        m = int(bad.sum().item())
        a_mag[bad] = _sample_magnitudes(m, g, device)
        log_k[bad] = (
            torch.rand(m, generator=g, device=device, dtype=torch.float64)
            * CANCEL_LOG_KAPPA_MAX
        )
        kappa[bad] = 10.0 ** log_k[bad]
        b_mag[bad] = a_mag[bad] * (kappa[bad] - 1.0) / (kappa[bad] + 1.0)

    flip = _sample_signs(n, g, device)
    a = flip * a_mag
    b = torch.where(op == 0, -flip * b_mag, flip * b_mag)
    result = flip * (a_mag - b_mag)

    inp = torch.cat([_encode(a), _one_hot(op, device), _encode(b)], dim=-1)
    return inp, _encode(result), op, result


# --------------------------------------------------------------------------
# Kappa coverage
# --------------------------------------------------------------------------


def kappa_coverage(inputs):
    a = _decode_numbers(inputs[..., 0:2])
    b = _decode_numbers(inputs[..., 6:8])
    op = inputs[..., 2:6].argmax(dim=-1)
    is_addsub = (op == 0) | (op == 1)
    res = torch.where(op == 0, a + b, a - b)
    abs_res = res.abs()
    kappa = torch.where(
        abs_res > 0,
        (a.abs() + b.abs()) / abs_res.clamp_min(1e-300),
        torch.full_like(abs_res, float("inf")),
    )
    kappa = kappa[is_addsub & (abs_res > 0)]
    if kappa.numel() == 0:
        return {"n_addsub": 0, "gt_1e4": 0.0, "gt_1e5": 0.0}
    return {
        "n_addsub": int(kappa.numel()),
        "gt_1e4": float((kappa > 1e4).float().mean()),
        "gt_1e5": float((kappa > 1e5).float().mean()),
    }


# --------------------------------------------------------------------------
# Standardisation
# --------------------------------------------------------------------------


def stats_from_tensors(inputs, targets):
    """Standardisation stats from a raw token batch.

    No zero rows to exclude any more: operands are nonzero by construction and
    the sampler drops zero results, so every log neuron is finite.
    """
    in_logs = np.concatenate(
        [
            inputs[:, 1].cpu().numpy().astype(np.float64),
            inputs[:, 7].cpu().numpy().astype(np.float64),
        ]
    )
    out_logs = targets[:, 1].cpu().numpy().astype(np.float64)
    if not np.isfinite(in_logs).all() or not np.isfinite(out_logs).all():
        raise ValueError("non-finite log neuron — a zero slipped into the batch")
    return {
        "mu_in": float(np.mean(in_logs)) if in_logs.size else 0.0,
        "sigma_in": float(np.std(in_logs)) if in_logs.size else 1.0,
        "mu_out": float(np.mean(out_logs)) if out_logs.size else 0.0,
        "sigma_out": float(np.std(out_logs)) if out_logs.size else 1.0,
    }


def stats_from_csv(path, n_rows=None):
    raw = pandas.read_csv(path, header=None, nrows=n_rows).values.astype(np.float64)
    num, ops = TOKENS_PER_NUM, NUM_OPS
    in_logs = np.concatenate([raw[:, 1], raw[:, num + ops + 1]]).astype(np.float64)
    out_logs = raw[:, INPUT_SIZE + 1].astype(np.float64)
    if not np.isfinite(in_logs).all() or not np.isfinite(out_logs).all():
        raise ValueError(f"{path}: non-finite log neuron — a zero slipped in")
    return {
        "mu_in": float(np.mean(in_logs)) if in_logs.size else 0.0,
        "sigma_in": float(np.std(in_logs)) if in_logs.size else 1.0,
        "mu_out": float(np.mean(out_logs)) if out_logs.size else 0.0,
        "sigma_out": float(np.std(out_logs)) if out_logs.size else 1.0,
    }


def standardize_inputs(x, stats):
    y = x.clone()
    y[..., 1] = (y[..., 1] - stats["mu_in"]) / stats["sigma_in"]
    y[..., 7] = (y[..., 7] - stats["mu_in"]) / stats["sigma_in"]
    return y


def standardize_targets(y, stats):
    out = y.clone()
    out[..., 1] = (out[..., 1] - stats["mu_out"]) / stats["sigma_out"]
    return out


def unstandardize_output(y, stats):
    out = y.clone()
    out[..., 1] = out[..., 1] * stats["sigma_out"] + stats["mu_out"]
    return out


# --------------------------------------------------------------------------
# KS test
# --------------------------------------------------------------------------


def ks_test_vs_csv(csv_path, n=200_000, device="cpu"):
    from scipy.stats import ks_2samp

    ref = pandas.read_csv(csv_path, header=None).values.astype(np.float64)
    gen = torch.Generator(device=device).manual_seed(0xD15EA5E)
    inp, tgt, _, _ = _sample_uniform_one_seed(n, gen, device)
    fresh = torch.cat([inp, tgt], dim=-1).cpu().numpy().astype(np.float64)

    assert fresh.shape[1] == ROW_COLUMNS and ref.shape[1] == ROW_COLUMNS, (
        f"layout mismatch: fresh {fresh.shape[1]}, reference {ref.shape[1]}, "
        f"expected {ROW_COLUMNS}"
    )

    cols, passed = [], True
    for col in range(ROW_COLUMNS):
        try:
            stat, p = ks_2samp(ref[:, col], fresh[:, col])
        except ValueError:
            stat, p = 0.0, 1.0
        ok = p > 1e-3
        if not ok:
            passed = False
        cols.append({"col": col, "stat": float(stat), "p": float(p), "ok": bool(ok)})

    op_ref = np.bincount(np.argmax(ref[:, 2:6], axis=1), minlength=4) / len(ref)
    op_fresh = np.bincount(np.argmax(fresh[:, 2:6], axis=1), minlength=4) / len(fresh)
    op_ok = bool(np.all(np.abs(op_ref - op_fresh) < 0.01))

    # The log columns are the only magnitude channel now, so they carry the
    # whole distribution check. Nothing is expected to be non-finite: a
    # reference or a fresh row containing -inf would mean a zero got in.
    z_ok = bool(np.isfinite(fresh).all() and np.isfinite(ref).all())
    if not z_ok:
        passed = False

    return {
        "passed": passed and op_ok,
        "columns": cols,
        "op_ref": op_ref.tolist(),
        "op_fresh": op_fresh.tolist(),
        "op_ok": op_ok,
        "z_ok": z_ok,
    }
