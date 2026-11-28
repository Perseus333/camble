"""Evaluation and reporting for the calculator model.

One encoding only: [sign, log10|value|], 2 tokens per number. The sign is 0 for
negative and 1 for positive. There is no is_zero token: zero encodes as
log10 = -inf, decodes back to exactly zero, and is treated as a miss rather
than a class.
"""

import torch

import helpers
import tokenizer

ALLOWED_ERROR = 5e-2  # 5%
LOG_CLIP = 30.0  # safely above any real log10 value for ±1e9 inputs


def evaluate(model, loader, device, stats):
    """Forward pass over a loader. Returns (predictions, targets), both RAW.

    Predictions come out of the model standardized, so they are
    un-standardized here. Targets are returned exactly as the loader produced
    them: `helpers.ArithmeticDataset` only standardizes targets when it was
    built with `stats`, and the metric needs raw targets. Passing a
    stats-carrying dataset here would therefore corrupt the metric, so callers
    build the dataset with `stats=None` and standardization for the forward
    pass happens below.
    """
    model.eval()
    all_predictions = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            inputs = helpers.standardize_inputs(inputs, stats)
            all_predictions.append(model(inputs).cpu())
            all_targets.append(targets)
    predictions = helpers.unstandardize_output(torch.cat(all_predictions), stats)
    return predictions, torch.cat(all_targets)


def _regress_coefficients(log_a, log_b, log_pred):
    """log_pred ~ intercept + a*log_a + b*log_b. Returns (int, a, b) or NaNs."""
    if len(log_pred) < 10:
        return float("nan"), float("nan"), float("nan")
    X = torch.tensor([[1.0, a, b] for a, b in zip(log_a, log_b)], dtype=torch.float32)
    y = torch.tensor(log_pred, dtype=torch.float32).unsqueeze(1)
    try:
        coeffs = torch.linalg.lstsq(X, y).solution.flatten().tolist()
        return coeffs[0], coeffs[1], coeffs[2]
    except Exception:
        return float("nan"), float("nan"), float("nan")


def compute_metrics(dataset, predictions, targets, tolerance=ALLOWED_ERROR):
    """Return a dict of all evaluation metrics. Call print_metrics to display."""
    rel_errors = []
    quantization_errors = []
    per_operator = {sym: [0, 0] for sym in tokenizer.OPERATOR_SYMBOLS}
    op_logs = {sym: {"a": [], "b": [], "p": []} for sym in tokenizer.OPERATOR_SYMBOLS}

    sign_correct = 0
    sign_total = 0
    pos_to_neg = 0
    neg_to_pos = 0
    zero_targets = 0
    zero_hits = 0

    for index in range(len(dataset)):
        input_vector, _ = dataset[index]
        pred_tokens = helpers.tokens_from_vector(predictions[index])
        targ_tokens = helpers.tokens_from_vector(targets[index])

        pred_number = tokenizer.detokenize_num(pred_tokens)
        targ_number = tokenizer.detokenize_num(targ_tokens)

        first_tokens, op_idx, second_tokens = helpers.split_input(input_vector)
        sym = tokenizer.OPERATOR_SYMBOLS[op_idx]
        true_number = helpers.exact_result(input_vector)

        # A decoded-zero target cannot exist (the generator never emits one),
        # and a decoded-zero prediction is a miss. Neither can carry a sign,
        # so both are kept out of the sign-accuracy denominator.
        if targ_number == 0:
            zero_targets += 1
            zero_hits += int(pred_number == 0)
        elif pred_number == 0:
            sign_total += 1
            zero_hits += 1
        else:
            sign_total += 1
            pred_sign = round(pred_tokens[0])
            targ_sign = round(targ_tokens[0])
            if pred_sign == targ_sign:
                sign_correct += 1
            elif targ_sign == 1 and pred_sign == 0:
                pos_to_neg += 1
            else:
                neg_to_pos += 1

        if true_number == 0:
            continue

        error = abs(pred_number - true_number) / abs(true_number)
        rel_errors.append(error)
        quantization_errors.append(abs(targ_number - true_number) / abs(true_number))
        per_operator[sym][1] += 1
        per_operator[sym][0] += int(error < tolerance)

        # Log-linear coefficients per operator. Zero magnitudes have no log,
        # so they are excluded; with the is_zero token gone this is the only
        # value that needs excluding.
        if targ_number != 0 and pred_number != 0:
            op_logs[sym]["a"].append(float(first_tokens[1]))
            op_logs[sym]["b"].append(float(second_tokens[1]))
            op_logs[sym]["p"].append(
                max(-LOG_CLIP, min(LOG_CLIP, float(pred_tokens[1])))
            )

    n = max(len(rel_errors), 1)
    metrics = {
        "n": len(rel_errors),
        "within5": sum(1 for e in rel_errors if e < tolerance) / n,
        "mean": sum(rel_errors) / n,
        "median": helpers.percentile(rel_errors, 0.50) if rel_errors else 0.0,
        "p90": helpers.percentile(rel_errors, 0.90) if rel_errors else 0.0,
        "p99": helpers.percentile(rel_errors, 0.99) if rel_errors else 0.0,
        "quantization_max": max(quantization_errors) if quantization_errors else 0.0,
        "zeros_target": zero_targets,
        "zero_hits": zero_hits,
        "sign_accuracy": sign_correct / max(sign_total, 1),
        "pos_to_neg": pos_to_neg,
        "neg_to_pos": neg_to_pos,
    }

    for sym, (within, total) in per_operator.items():
        metrics[f"op_{sym}"] = within / max(total, 1)

    for sym, data in op_logs.items():
        c_int, c_a, c_b = _regress_coefficients(data["a"], data["b"], data["p"])
        metrics[f"coef_{sym}_int"] = c_int
        metrics[f"coef_{sym}_a"] = c_a
        metrics[f"coef_{sym}_b"] = c_b

    return metrics


def print_metrics(metrics, label="test"):
    print(f"\n=== {label} metrics (n={metrics['n']}) ===")
    print(f"  within5          {metrics['within5']:6.1%}")
    print(f"  mean             {metrics['mean']:7.4f}")
    print(f"  median           {metrics['median']:7.4f}")
    print(f"  p90              {metrics['p90']:7.4f}")
    print(f"  p99              {metrics['p99']:7.4f}")
    print(f"  quantization_max {metrics['quantization_max']:7.4f}")
    print(f"  sign_accuracy    {metrics['sign_accuracy']:6.2%}")
    print(
        f"  zeros in target  {metrics['zeros_target']}  "
        f"(predicted exactly zero: {metrics['zero_hits']})"
    )
    print("  per operator (within5):")
    for sym in tokenizer.OPERATOR_SYMBOLS:
        print(f"    {sym}  {metrics.get(f'op_{sym}', 0):6.1%}")
    print("  coefficients (target for + and *: a,b near +1;  for - and /: a~+1, b~-1):")
    for sym in tokenizer.OPERATOR_SYMBOLS:
        c_int = metrics.get(f"coef_{sym}_int", float("nan"))
        c_a = metrics.get(f"coef_{sym}_a", float("nan"))
        c_b = metrics.get(f"coef_{sym}_b", float("nan"))
        print(f"    {sym}  int={c_int:+.4f}  a={c_a:+.4f}  b={c_b:+.4f}")


def describe(input_vector, predicted_vector, target_vector):
    first_tokens, operator_index, second_tokens = helpers.split_input(input_vector)

    first_number = tokenizer.detokenize_num(first_tokens)
    second_number = tokenizer.detokenize_num(second_tokens)
    operator_symbol = tokenizer.OPERATOR_SYMBOLS[operator_index]

    predicted_tokens = helpers.tokens_from_vector(predicted_vector)
    predicted_number = tokenizer.detokenize_num(predicted_tokens)

    target_tokens = helpers.tokens_from_vector(target_vector)
    target_number = tokenizer.detokenize_num(target_tokens)

    if target_number != 0:
        error = abs((predicted_number - target_number) / target_number)
    else:
        error = abs(predicted_number)
    result_status = "correct" if error < ALLOWED_ERROR else "wrong"

    return (
        f"{first_number:g} {operator_symbol} {second_number:g} \t= {target_number:g}"
        f"\t\tpredicted={predicted_number:g}\t{result_status}\t(err: {error:.2f})"
    )
