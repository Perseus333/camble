import random

import numpy
import torch
from torch import nn
from torch.utils.data import DataLoader

import dataset_gen
import helpers
import tokenizer
from evaluate import (
    describe,
    division_diagnostics,
    error_report,
    evaluate,
    sign_confusion,
)
from model import ArithmeticDataset, CalculatorMLP, compute_stats

DEVICE = "cpu"
TRAINING_FILENAME = "training_data.csv"
TESTING_FILENAME = "testing_data.csv"
DATASET_SIZE = 100_000
TESTING_PERCENTAGE = 20  # %
EPOCH_COUNT = 50
LEARNING_RATE = 0.001  # typ. for Adam ~ 0.001
BATCH_SIZE = 256
HIDDEN_LAYERS = (64, 64, 64)


def train(model, loader, loss_function, stats):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCH_COUNT, eta_min=1e-5
    )
    model.train()
    for epoch in range(EPOCH_COUNT):
        total_loss = 0.0
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            inputs = helpers.standardize_inputs(inputs, stats)
            targets = helpers.standardize_targets(targets, stats)
            predictions = model(inputs)
            loss = loss_function(predictions, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss = total_loss + loss.item() * len(inputs)
        average_loss = total_loss / len(loader.dataset)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch:3d}  loss {average_loss:.6f}  lr {current_lr:.6f}")
        scheduler.step()


def main():
    torch.manual_seed(42)
    numpy.random.seed(42)
    random.seed(42)

    tokens_per_number = tokenizer.TOKENS_PER_NUMBER
    input_size = 2 * tokens_per_number + tokenizer.NUM_OPERATORS  # 3+4+3 = 10
    output_size = tokens_per_number  # 3

    training_size = int(DATASET_SIZE * (1 - (TESTING_PERCENTAGE / 100)))
    testing_size = int(DATASET_SIZE * (TESTING_PERCENTAGE / 100))

    dataset_gen.create_dataset(TRAINING_FILENAME, training_size)
    dataset_gen.create_dataset(TESTING_FILENAME, testing_size)

    stats = compute_stats(TRAINING_FILENAME, input_size, output_size)
    print(f"standardization stats: {stats}")

    training_dataset = ArithmeticDataset(TRAINING_FILENAME, input_size, output_size)
    training_loader = DataLoader(training_dataset, batch_size=BATCH_SIZE, shuffle=True)

    testing_dataset = ArithmeticDataset(TESTING_FILENAME, input_size, output_size)
    evaluation_loader = DataLoader(
        testing_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    model = CalculatorMLP(input_size, output_size, HIDDEN_LAYERS).to(DEVICE)
    loss_function = nn.MSELoss()

    train(model, training_loader, loss_function, stats)

    predictions, targets = evaluate(model, evaluation_loader, DEVICE, stats)
    print("\n--- TEST SET ---")
    sign_confusion(predictions, targets)
    error_report(testing_dataset, predictions, targets)
    division_diagnostics(testing_dataset, predictions, targets)

    train_eval_loader = DataLoader(
        training_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    train_predictions, train_targets = evaluate(model, train_eval_loader, DEVICE, stats)
    print("\n--- TRAINING SET ---")
    error_report(training_dataset, train_predictions, train_targets)

    print("\n=== sample predictions ===")
    for index in range(10):
        input_vector, _ = testing_dataset[index]
        print(describe(input_vector, predictions[index], targets[index]))


if __name__ == "__main__":
    main()
