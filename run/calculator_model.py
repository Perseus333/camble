import torch
from torch import nn


class CalculatorMLP(nn.Module):
    """Single-seed MLP used by train.py, calculator.py and extrapolation_test.py.

    `run/model.py` holds the batched-seed architecture the sweep uses. The two
    are different modules, not two generations of the same one.
    """

    def __init__(self, input_size, output_size, hidden_sizes):
        super().__init__()
        layers = []
        previous_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            previous_size = hidden_size
        layers.append(nn.Linear(previous_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)
