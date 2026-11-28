"""Metrics + bins.  Fixes the within0.5 mislabel and matches old code exactly
on the key fields (verified by test_data.test_metric_port).

Numbers are [sign, log10|value|] — the is_zero token is gone. Zero has no
encoding, so every row here is a genuine nonzero row and the only zero-related
bookkeeping left is `zero_hits`, which counts predictions that decoded to zero
(always a miss, and always outside the domain the model was trained on).
"""

import numpy as np
import torch

import tokenizer
import data as D

TOL = 5e-2


def _decode_tokens(tokens):
    """[sign, log10|value|] token rows -> float64 physical values.

    There is no zero token. Zero is what a log at or below LOG10_MIN decodes
    to, and every caller filters those rows out rather than scoring them.
    """
    t = tokens.to(torch.float64)
    sign = torch.where(t[..., 0].round().clamp(0, 1) == 1, 1.0, -1.0)
    num = sign * (10.0 ** t[..., 1].clamp(-300, 300))
    return torch.where(t[..., 1] <= tokenizer.LOG10_MIN, torch.zeros_like(num), num)


def _decode_inputs(inputs):
    a = _decode_tokens(inputs[..., 0:2])
    b = _decode_tokens(inputs[..., 6:8])
    op = inputs[..., 2:6].argmax(dim=-1)
    return a, b, op


def _exact_from_inputs(inputs):
    a, b, op = _decode_inputs(inputs)
    out = torch.empty_like(a)
    for i, fn in enumerate(tokenizer.OPERATORS):
        m = op == i
        if m.any():
            out[m] = fn(a[m], b[m])
    return out


def compute_metrics(inputs, preds, targets):
    a, b, op = _decode_inputs(inputs)
    true_num = _exact_from_inputs(inputs)
    pred_num = _decode_tokens(preds)
    targ_num = _decode_tokens(targets)

    pred_sign = preds[..., 0].round().clamp(0, 1)
    targ_sign = targets[..., 0].round().clamp(0, 1)

    # Zero results cannot be scored — the relative error has no denominator —
    # and they are outside the domain: the generator rejects them, so the
    # reference sets contain none. Nothing is dropped in practice.
    is_zero = true_num == 0
    nonzero = ~is_zero
    rel_err = torch.where(
        nonzero,
        (pred_num - true_num).abs() / true_num.abs().clamp_min(1e-300),
        torch.full_like(pred_num, float("nan")),
    )

    errs = rel_err[nonzero]
    n = int(errs.numel())

    # FIXED: proper key names for sub-1% thresholds.
    within_specs = [
        (0.005, "within0_5"),
        (0.01, "within1"),
        (0.02, "within2"),
        (0.05, "within5"),
        (0.10, "within10"),
    ]
    within = {
        name: float((errs < t).float().mean()) if n > 0 else 0.0
        for t, name in within_specs
    }

    if n > 0:
        quant = {
            "p50": float(errs.quantile(0.50)),
            "p90": float(errs.quantile(0.90)),
            "p99": float(errs.quantile(0.99)),
            "p99_9": float(errs.quantile(0.999)),
            "mean_log_err": float(errs.clamp_min(1e-30).log10().mean()),
        }
    else:
        quant = {
            k: float("nan") for k in ("p50", "p90", "p99", "p99_9", "mean_log_err")
        }

    sign_total = int(nonzero.sum().item())
    sign_correct = int(((pred_sign == targ_sign) & nonzero).sum().item())
    sign_acc = sign_correct / max(sign_total, 1)

    zero_targets = int(is_zero.sum().item())
    # What used to be read off the is_zero head is now read off the magnitude:
    # a prediction at or below LOG10_MIN is the model saying "this is zero".
    zero_hits = int(((preds[..., 1] <= tokenizer.LOG10_MIN) & nonzero).sum().item())

    per_op = {}
    for i, sym in enumerate(tokenizer.OPERATOR_SYMBOLS):
        m = (op == i) & nonzero
        k = int(m.sum().item())
        if k == 0:
            per_op[f"op_{sym}_within5"] = 0.0
            per_op[f"op_{sym}_within1"] = 0.0
            continue
        e = rel_err[m]
        per_op[f"op_{sym}_within5"] = float((e < 0.05).float().mean())
        per_op[f"op_{sym}_within1"] = float((e < 0.01).float().mean())

    scalar = {
        "n_nonzero": n,
        **within,
        **quant,
        "sign_accuracy": sign_acc,
        "zero_targets": zero_targets,
        "zero_hits": zero_hits,
        **per_op,
    }
    per_row = {
        "a": a.numpy(),
        "b": b.numpy(),
        "op": op.numpy(),
        "true_num": true_num.numpy(),
        "pred_num": pred_num.numpy(),
        "rel_err": rel_err.numpy(),
        # Always False — kept as the row filter for anything that scores a
        # prediction, now that no zero can be encoded.
        "is_zero": is_zero.numpy(),
    }
    return scalar, per_row


def _bin_apply(name, a, b, op, rel_err):
    abs_a = np.abs(a)
    abs_b = np.abs(b)

    if name == "kappa":
        is_addsub = (op == 0) | (op == 1)
        res = np.where(op == 0, a + b, a - b)
        abs_res = np.abs(res)
        kappa = np.where(
            abs_res > 0, (abs_a + abs_b) / np.maximum(abs_res, 1e-300), np.inf
        )
        m_add = is_addsub & (kappa <= 1 + 1e-6)
        m_sub = is_addsub & (kappa > 1 + 1e-6)
        return {
            "add": m_add,
            "sub_k1_3": m_sub & (kappa <= 3),
            "sub_k3_10": m_sub & (kappa > 3) & (kappa <= 10),
            "sub_k10_100": m_sub & (kappa > 10) & (kappa <= 100),
            "sub_k100_1e4": m_sub & (kappa > 100) & (kappa <= 1e4),
            "sub_k1e4_1e5": m_sub & (kappa > 1e4) & (kappa <= 1e5),
            "sub_k_gt_1e5": m_sub & (kappa > 1e5),
        }

    if name == "dlog":
        d = np.abs(
            np.log10(np.maximum(abs_a, 1e-300)) - np.log10(np.maximum(abs_b, 1e-300))
        )
        return {
            "dlog_0_04": (d >= 0) & (d < 0.04),
            "dlog_04_3": (d >= 0.04) & (d < 0.3),
            "dlog_3_1": (d >= 0.3) & (d < 1.0),
            "dlog_1_3": (d >= 1.0) & (d < 3.0),
            "dlog_3p": d >= 3.0,
        }

    if name == "mag":
        m = np.maximum(
            np.abs(np.log10(np.maximum(abs_a, 1e-300))),
            np.abs(np.log10(np.maximum(abs_b, 1e-300))),
        )
        return {
            "mag_0_4": (m >= 0) & (m < 4),
            "mag_4_7": (m >= 4) & (m < 7),
            "mag_7p": m >= 7,
        }

    if name == "op":
        return {f"op_{s}": (op == i) for i, s in enumerate(tokenizer.OPERATOR_SYMBOLS)}

    raise ValueError(name)


def compute_bins(per_row, family):
    a, b, op = per_row["a"], per_row["b"], per_row["op"]
    is_zero, err = per_row["is_zero"], per_row["rel_err"]
    # is_zero is always False now; it stays as the one place that decides which
    # rows are scored, so a future source of zero rows cannot leak into a bin.
    valid = ~np.isnan(err) & ~is_zero
    is_err = valid & (err >= TOL)
    total_err = max(int(is_err.sum()), 1)

    rows = []
    for label, mask in _bin_apply(family, a, b, op, err).items():
        m = mask & valid
        n = int(m.sum())
        if n == 0:
            rows.append(
                {"bin": label, "n": 0, "within5": 0.0, "within1": 0.0, "err_share": 0.0}
            )
            continue
        e = err[m]
        rows.append(
            {
                "bin": label,
                "n": n,
                "within5": float((e < 0.05).float().mean())
                if hasattr(e, "float")
                else float((e < 0.05).mean()),
                "within1": float((e < 0.01).mean()),
                "err_share": int((e >= TOL).sum()) / total_err,
            }
        )
    return rows


def coefficient_diagnostics(per_row):
    a, b, op = per_row["a"], per_row["b"], per_row["op"]
    is_zero, pred = per_row["is_zero"], per_row["pred_num"]

    out = {}
    for i, sym in enumerate(tokenizer.OPERATOR_SYMBOLS):
        m = (op == i) & ~is_zero & (pred > 0)
        if int(m.sum()) < 10:
            for suff in ("int", "a", "b"):
                out[f"coef_{sym}_{suff}"] = float("nan")
            continue
        la = np.log10(np.abs(a[m]))
        lb = np.log10(np.abs(b[m]))
        lp = np.log10(pred[m])
        X = np.stack([np.ones_like(la), la, lb], axis=1)
        try:
            coefs, *_ = np.linalg.lstsq(X, lp, rcond=None)
            out[f"coef_{sym}_int"] = float(coefs[0])
            out[f"coef_{sym}_a"] = float(coefs[1])
            out[f"coef_{sym}_b"] = float(coefs[2])
        except np.linalg.LinAlgError:
            for suff in ("int", "a", "b"):
                out[f"coef_{sym}_{suff}"] = float("nan")
    return out
