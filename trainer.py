import torch
from torch import nn
from torch.utils.data import DataLoader

import dataset_gen
import tokenizer
from model import ArithmeticDataset, CalculatorMLP

DEVICE = "cpu"
TRAINING_FILENAME = "training_data.csv"
TESTING_FILENAME = "testing_data.csv"
DATASET_SIZE = 100_000
TESTING_PERCENTAGE = 20  # %
EPOCH_COUNT = 50
LEARNING_RATE = 0.0025  # typ. for Adam ~ 0.001
BATCH_SIZE = 256
ALLOWED_ERROR = 5e-2  # 5%
HIDDEN_LAYERS = (50, 50, 50)


def train(model, loader, loss_function):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.train()
    for epoch in range(EPOCH_COUNT):
        total_loss = 0.0
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            predictions = model(inputs)
            loss = loss_function(predictions, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss = total_loss + loss.item() * len(inputs)
        average_loss = total_loss / len(loader.dataset)
        print(f"epoch {epoch:3d}  loss {average_loss:.6f}")


def evaluate(model, loader):
    model.eval()
    all_predictions = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            all_predictions.append(model(inputs).cpu())
            all_targets.append(targets)
    return torch.cat(all_predictions), torch.cat(all_targets)


def tokens_from_vector(vector):
    tokens = []
    for value in vector:
        tokens.append(round(float(value)))

    tokens[0] = max(0, min(1, tokens[0]))  # sign bit
    for position in range(1, len(tokens) - 1):
        tokens[position] = max(0, min(9, tokens[position]))  # mantissa digits

    return tokens


def split_input(input_vector):
    tokens_per_number = tokenizer.MANTISSA_PRECISION + 2  # sign + digits + exp

    first_number_tokens = tokens_from_vector(input_vector[:tokens_per_number])

    operator_start = tokens_per_number
    operator_end = operator_start + tokenizer.NUM_OPERATORS
    operator_tokens = input_vector[operator_start:operator_end]
    operator_index = int(torch.as_tensor(operator_tokens).argmax())

    second_number_start = operator_end
    second_number_end = second_number_start + tokens_per_number
    second_number_slice = input_vector[second_number_start:second_number_end]
    second_number_tokens = tokens_from_vector(second_number_slice)

    return first_number_tokens, operator_index, second_number_tokens


def describe(input_vector, predicted_vector, target_vector):
    first_tokens, operator_index, second_tokens = split_input(input_vector)

    first_number = tokenizer.detokenize_num(first_tokens)
    second_number = tokenizer.detokenize_num(second_tokens)
    operator_symbol = tokenizer.OPERATOR_SYMBOLS[operator_index]

    predicted_tokens = tokens_from_vector(predicted_vector)
    predicted_number = tokenizer.detokenize_num(predicted_tokens)

    target_tokens = tokens_from_vector(target_vector)
    target_number = tokenizer.detokenize_num(target_tokens)

    error = abs((predicted_number - target_number) / target_number)
    if error < ALLOWED_ERROR:
        result_status = "correct"
    else:
        result_status = "wrong"

    return (
        f"{first_number:g} {operator_symbol} {second_number:g} \t= {target_number:g}"
        f"\t\tpredicted={predicted_number:g}\t{result_status}\t(err: {error:.2f})"
    )


def sign_confusion(predictions, targets):
    agree_pos = agree_neg = pos_to_neg = neg_to_pos = 0
    zeros = 0
    raw_sign_true_pos = []  # model's raw output on the sign neuron
    raw_sign_true_neg = []

    for predicted_vector, target_vector in zip(predictions, targets):
        predicted_tokens = tokens_from_vector(predicted_vector)
        target_tokens = tokens_from_vector(target_vector)

        predicted_sign = predicted_tokens[0]
        target_sign = target_tokens[0]

        # true result == 0 is encoded as sign 1, so pull it out or it pollutes bucket A
        if all(digit == 0 for digit in target_tokens[1:4]):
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

    total = agree_pos + agree_neg + pos_to_neg + neg_to_pos
    print("\n=== sign confusion (zeros excluded) ===")
    print(f"              pred +      pred -")
    print(f"  true +   {agree_pos:8d}   {pos_to_neg:8d}   <- bucket A")
    print(f"  true -   {neg_to_pos:8d}   {agree_neg:8d}   <- bucket B")
    print(f"  zeros excluded: {zeros}")
    print(f"  A/B ratio       : {pos_to_neg / max(neg_to_pos, 1):.2f}")
    print(
        f"  mean raw sign out | true + : {sum(raw_sign_true_pos) / len(raw_sign_true_pos):.3f}"
    )
    print(
        f"  mean raw sign out | true - : {sum(raw_sign_true_neg) / len(raw_sign_true_neg):.3f}"
    )


def exact_result(input_vector):
    """The exact arithmetic answer for the inputs the model actually saw."""
    first_tokens, operator_index, second_tokens = split_input(input_vector)
    first_number = tokenizer.detokenize_num(first_tokens)
    second_number = tokenizer.detokenize_num(second_tokens)
    return tokenizer.OPERATORS[operator_index](first_number, second_number)


def percentile(values, fraction):
    ordered = sorted(values)
    position = min(len(ordered) - 1, int(fraction * len(ordered)))
    return ordered[position]


def error_report(dataset, predictions, targets, tolerance=ALLOWED_ERROR):
    vs_target = []  # error against the rounded, representable target
    vs_true = []  # error against the exact arithmetic result
    quantization = []  # how far the rounded target itself is from the truth
    per_operator = {symbol: [0, 0] for symbol in tokenizer.OPERATOR_SYMBOLS}
    zero_targets = 0
    zero_hits = 0

    for index in range(len(dataset)):
        input_vector, _ = dataset[index]
        predicted_number = tokenizer.detokenize_num(
            tokens_from_vector(predictions[index])
        )
        target_number = tokenizer.detokenize_num(tokens_from_vector(targets[index]))

        _, operator_index, _ = split_input(input_vector)
        symbol = tokenizer.OPERATOR_SYMBOLS[operator_index]
        true_number = exact_result(input_vector)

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
            f"median {percentile(values, 0.50):7.3f}  "
            f"p90 {percentile(values, 0.90):7.3f}  "
            f"p99 {percentile(values, 0.99):7.3f}  "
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


def main():
    tokens_per_number = tokenizer.MANTISSA_PRECISION + 2
    input_size = 2 * tokens_per_number + tokenizer.NUM_OPERATORS  # 5+4+5 = 14
    output_size = tokens_per_number  # 5

    TRAINING_SIZE = int(DATASET_SIZE * (1 - (TESTING_PERCENTAGE / 100)))
    TESTING_SIZE = int(DATASET_SIZE * (TESTING_PERCENTAGE / 100))

    dataset_gen.create_dataset(TRAINING_FILENAME, TRAINING_SIZE)
    dataset_gen.create_dataset(TESTING_FILENAME, TESTING_SIZE)

    training_dataset = ArithmeticDataset(TRAINING_FILENAME, input_size, output_size)
    training_loader = DataLoader(training_dataset, batch_size=BATCH_SIZE, shuffle=True)

    testing_dataset = ArithmeticDataset(TESTING_FILENAME, input_size, output_size)
    evaluation_loader = DataLoader(
        testing_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    model = CalculatorMLP(input_size, output_size, HIDDEN_LAYERS).to(DEVICE)
    loss_function = nn.MSELoss()

    train(model, training_loader, loss_function)

    predictions, targets = evaluate(model, evaluation_loader)
    sign_confusion(predictions, targets)
    error_report(testing_dataset, predictions, targets)

    print("\n=== sample predictions ===")
    for index in range(10):
        input_vector, _ = testing_dataset[index]
        print(describe(input_vector, predictions[index], targets[index]))


if __name__ == "__main__":
    main()
