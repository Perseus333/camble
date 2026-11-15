"""Single-run training for the Epic Calculator model."""

import random
import time

import numpy
import torch
from torch import nn
from torch.utils.data import DataLoader

import dataset_gen
import helpers
import tokenizer
from evaluate import compute_metrics, describe, evaluate, print_metrics
from model import ArithmeticDataset, CalculatorMLP, compute_stats

DEVICE = "cpu"
TRAINING_FILENAME = "training_data.csv"
TESTING_FILENAME = "testing_data.csv"
DATASET_SIZE = 100_000
TESTING_PERCENTAGE = 20
EPOCH_COUNT = 50
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
HIDDEN_LAYERS = (128, 128, 128)
SEED = 42


def train(model, loader, loss_function, stats):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCH_COUNT, eta_min=1e-5
    )
    model.train()
    for epoch in range(EPOCH_COUNT):
        total_loss = 0.0
        for inputs, targets in loader:
            inputs = helpers.standardize_inputs(inputs.to(DEVICE), stats)
            targets = helpers.standardize_targets(targets.to(DEVICE), stats)
            loss = loss_function(model(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(inputs)
        average_loss = total_loss / len(loader.dataset)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch:3d}  loss {average_loss:.6f}  lr {current_lr:.6f}")
        scheduler.step()


def main():
    torch.manual_seed(SEED)
    numpy.random.seed(SEED)
    random.seed(SEED)

    tokens_per_number = tokenizer.TOKENS_PER_NUMBER
    input_size = 2 * tokens_per_number + tokenizer.NUM_OPERATORS
    output_size = tokens_per_number

    training_size = int(DATASET_SIZE * (1 - TESTING_PERCENTAGE / 100))
    testing_size = int(DATASET_SIZE * TESTING_PERCENTAGE / 100)

    dataset_gen.create_dataset(TRAINING_FILENAME, training_size)
    dataset_gen.create_dataset(TESTING_FILENAME, testing_size)

    stats = compute_stats(TRAINING_FILENAME, input_size, output_size)
    print(f"standardization stats: {stats}")

    training_dataset = ArithmeticDataset(TRAINING_FILENAME, input_size, output_size)
    testing_dataset = ArithmeticDataset(TESTING_FILENAME, input_size, output_size)

    training_loader = DataLoader(training_dataset, batch_size=BATCH_SIZE, shuffle=True)
    evaluation_loader = DataLoader(
        testing_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    model = CalculatorMLP(input_size, output_size, HIDDEN_LAYERS).to(DEVICE)
    loss_function = nn.MSELoss()

    t0 = time.time()
    train(model, training_loader, loss_function, stats)
    print(f"training took {time.time() - t0:.1f}s")

    predictions, targets = evaluate(model, evaluation_loader, DEVICE, stats)
    metrics = compute_metrics(testing_dataset, predictions, targets)
    print_metrics(metrics, label="test")

    print("\n=== sample predictions ===")
    for index in range(10):
        input_vector, _ = testing_dataset[index]
        print(describe(input_vector, predictions[index], targets[index]))


if __name__ == "__main__":
    main()
