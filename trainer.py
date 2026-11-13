import torch
from torch import nn
from torch.utils.data import DataLoader

import tokenizer
from model import ArithmeticDataset, CalculatorMLP

DEVICE = "cpu"
DATASET_FILENAME = "training_data.csv"
EPOCH_COUNT = 1
LEARNING_RATE = 0.0025  # typ. for Adam ~ 0.001
BATCH_SIZE = 256
ALLOWED_ERROR = 5e-2  # 5%
HIDDEN_LAYERS = (56, 56)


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


def main():
    tokens_per_number = tokenizer.MANTISSA_PRECISION + 2
    input_size = 2 * tokens_per_number + tokenizer.NUM_OPERATORS  # 5+4+5 = 14
    output_size = tokens_per_number  # 5

    dataset = ArithmeticDataset(DATASET_FILENAME, input_size, output_size)
    training_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    evaluation_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = CalculatorMLP(input_size, output_size, HIDDEN_LAYERS).to(DEVICE)
    loss_function = nn.MSELoss()

    train(model, training_loader, loss_function)

    predictions, targets = evaluate(model, evaluation_loader)  # order now matches ds

    print("\n=== sample predictions ===")
    for index in range(min(10, len(dataset))):
        input_vector, target_vector = dataset[index]
        print(describe(input_vector, predictions[index], target_vector))


if __name__ == "__main__":
    main()
