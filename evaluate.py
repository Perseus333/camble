"""Evaluation and reporting for the calculator model."""

import math

import torch

import helpers
import tokenizer

ALLOWED_ERROR = 5e-2  # 5%


def evaluate(model, loader, device, stats):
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


def describe(input_vector, predicted_vector, target_vector):
    first_tokens, operator_index, second_tokens = helpers.split_input(input_vector)

    first_number = tokenizer.detokenize_num(first_tokens)
    second_number = tokenizer.detokenize_num(second_tokens)
    operator_symbol = tokenizer.OPERATOR_SYMBOLS[operator_index]

    predicted_tokens = helpers.tokens_from_vector(predicted_vector)
    predicted_number = tokenizer.detokenize_num(predicted_tokens)

    target_tokens = helpers.tokens_from_vector(target_vector)
    target_number = tokenizer.detokenize_num(target_tokens)

    error = abs((predicted_number - target_number) / target_number)
    result_status = "correct" if error < ALLOWED_ERROR else "wrong"

    return (
        f"{first_number:g} {operator_symbol} {second_number:g} \t= {target_number:g}"
        f"\t\tpredicted={predicted_number:g}\t{result_status}\t(err: {error:.2f})"
    )


def sign_confusion(predictions, targets):
    agree_pos = agree_neg = pos_to_neg = neg_to_pos = 0
    zeros = 0
    raw_sign_true_pos = []
    raw_sign_true_neg = []

    for predicted_vector, target_vector in zip(predictions, targets):
        predicted_tokens = helpers.tokens_from_vector(predicted_vector)
        target_tokens = helpers.tokens_from_vector(target_vector)

        predicted_sign = predicted_tokens[0]
        target_sign = target_tokens[0]
        target_is_zero = target_tokens[1]

        if target_is_zero == 1:
            zeros += 1
            continue

        if target_sign == 1:
            raw_sign_true_pos.append(float(predicted_vector[0]))
            if predicted_sign == 1:
                agree_pos += 1
            else:
                pos_to_neg += 1
        else:
            raw_sign_true_neg.append(float(predicted_vector[0]))
            if predicted_sign == 0:
                agree_neg += 1
            else:
                neg_to_pos += 1

    print("\n=== sign confusion (zeros excluded) ===")
    print("              pred +      pred -")
    print(f"  true +   {agree_pos:8d}   {pos_to_neg:8d}   <- bucket A")
    print(f"  true -   {neg_to_pos:8d}   {agree_neg:8d}   <- bucket B")
    print(f"  zeros excluded: {zeros}")
    print(f"  A/B ratio       : {pos_to_neg / max(neg_to_pos, 1):.2f}")
    if raw_sign_true_pos:
        print(
            f"  mean raw sign out | true + : "
            f"{sum(raw_sign_true_pos) / len(raw_sign_true_pos):.3f}"
        )
    if raw_sign_true_neg:
        print(
            f"  mean raw sign out | true - : "
            f"{sum(raw_sign_true_neg) / len(raw_sign_true_neg):.3f}"
        )


def error_report(dataset, predictions, targets, tolerance=ALLOWED_ERROR):
    vs_target = []
    vs_true = []
    quantization = []
    per_operator = {symbol: [0, 0] for symbol in tokenizer.OPERATOR_SYMBOLS}
    zero_targets = 0
    zero_hits = 0

    for index in range(len(dataset)):
        input_vector, _ = dataset[index]
        predicted_number = tokenizer.detokenize_num(
            helpers.tokens_from_vector(predictions[index])
        )
        target_number = tokenizer.detokenize_num(
            helpers.tokens_from_vector(targets[index])
        )

        _, operator_index, _ = helpers.split_input(input_vector)
        symbol = tokenizer.OPERATOR_SYMBOLS[operator_index]
        true_number = helpers.exact_result(input_vector)

        if target_number == 0:
            zero_targets += 1
            zero_hits += int(predicted_number == 0)
        else:
            vs_target.append(abs(predicted_number - target_number) / abs(target_number))

        if true_number == 0:
            continue
        error = abs(predicted_number - true_number) / abs(true_number)
        vs_true.append(error)
        quantization.append(abs(target_number - true_number) / abs(true_number))
        per_operator[symbol][1] += 1
        per_operator[symbol][0] += int(error < tolerance)

    def summarize(name, values):
        if not values:
            return
        within = sum(1 for value in values if value < tolerance) / len(values)
        print(
            f"{name:14s} mean {sum(values) / len(values):7.3f}  "
            f"median {helpers.percentile(values, 0.50):7.3f}  "
            f"p90 {helpers.percentile(values, 0.90):7.3f}  "
            f"p99 {helpers.percentile(values, 0.99):7.3f}  "
            f"within {tolerance:.0%}: {within:6.1%}"
        )

    print(f"\n=== error report (tolerance {tolerance:.0%}, n={len(vs_true)}) ===")
    summarize("vs target", vs_target)
    summarize("vs true", vs_true)
    print(
        f"{'quantization':14s} mean {sum(quantization) / len(quantization):7.3f}  "
        f"max {max(quantization):7.3f}   <- error baked in by rounding the target"
    )
    print(f"zeros in target: {zero_targets}  (predicted exactly zero: {zero_hits})")
    print("\nper operator (vs true, within tolerance):")
    for symbol, (within, total) in per_operator.items():
        if total:
            print(f"  {symbol}  {within:6d}/{total:6d}  {within / total:6.1%}")


def division_diagnostics(dataset, predictions, targets):
    """Three diagnostic tests for division rows only.

    Test 1 (bias): mean(log_pred - log_true). Positive => systematic overprediction.
    Test 2 (linearity): regress log_pred ~ intercept + a*log_a + b*log_b.
                       Target: ~ 0 + 1*log_a - 1*log_b (since log(a/b) = log a - log b).
    Test 3 (coverage): within-5% per |log_true| bucket. Tells you whether errors
                       live in the dense middle (near 1) or the sparse tails.
    """
    log_a_list = []
    log_b_list = []
    log_pred_list = []
    log_true_list = []
    rel_err_list = []

    for index in range(len(dataset)):
        input_vector, _ = dataset[index]
        first_tokens, operator_index, second_tokens = helpers.split_input(input_vector)

        if tokenizer.OPERATOR_SYMBOLS[operator_index] != "/":
            continue

        target_tokens = helpers.tokens_from_vector(targets[index])
        if target_tokens[1] == 1:  # true result is zero
            continue

        true_number = helpers.exact_result(input_vector)
        if true_number == 0:
            continue

        log_a = float(first_tokens[2])
        log_b = float(second_tokens[2])
        log_true = math.log10(abs(true_number))
        log_pred = max(-10.0, min(10.0, float(predictions[index][2])))

        rel_err = abs(10 ** (log_pred - log_true) - 1)

        log_a_list.append(log_a)
        log_b_list.append(log_b)
        log_pred_list.append(log_pred)
        log_true_list.append(log_true)
        rel_err_list.append(rel_err)

    n = len(log_pred_list)
    if n == 0:
        print("\n=== division diagnostics: no rows ===")
        return

    within_5 = sum(1 for e in rel_err_list if e < 0.05) / n
    print(f"\n=== division diagnostics (n={n}) ===")
    print(
        f"  division within 5%: {within_5:.1%}, "
        f"median rel-err: {helpers.percentile(rel_err_list, 0.50):.3f}"
    )

    # Test 1: bias
    residuals = [p - t for p, t in zip(log_pred_list, log_true_list)]
    mean_residual = sum(residuals) / n
    print(f"Test 1 - bias: mean(log_pred - log_true) = {mean_residual:+.4f}")
    print("  (positive => systematic overprediction; target: near 0)")

    # Test 2: linearity regression log_pred ~ intercept + a*log_a + b*log_b
    X = torch.tensor([[1.0, a, b] for a, b in zip(log_a_list, log_b_list)])
    y = torch.tensor(log_pred_list).unsqueeze(1)
    coeffs = torch.linalg.lstsq(X, y).solution.flatten().tolist()
    intercept, coef_a, coef_b = coeffs
    print(
        f"Test 2 - linearity: log_pred ~ {intercept:+.4f} "
        f"+ {coef_a:+.4f}*log_a + {coef_b:+.4f}*log_b"
    )
    print("  (target: ~ 0.0000 + 1.0000*log_a - 1.0000*log_b)")

    # Test 3: bucket by |log_true|
    buckets = [(0.0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, float("inf"))]
    print("Test 3 - where errors live (within 5% per |log_true| bucket):")
    for lo, hi in buckets:
        indices = [i for i, t in enumerate(log_true_list) if lo <= abs(t) < hi]
        if not indices:
            continue
        within = sum(1 for i in indices if rel_err_list[i] < 0.05)
        hi_label = "inf" if hi == float("inf") else f"{hi:.1f}"
        print(
            f"  |log_true| in [{lo:.1f}, {hi_label}): "
            f"{within:4d}/{len(indices):4d} = {within / len(indices):6.1%}"
        )
