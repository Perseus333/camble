import numpy
import pandas
import torch
from torch import nn
from torch.utils.data import Dataset

import tokenizer


def compute_stats(path, input_size, output_size):
    """Standardization stats for the log neurons, computed on training data only."""
    dataframe = pandas.read_csv(path, header=None)
    raw = dataframe.values.astype("float32")

    num_block = tokenizer.TOKENS_PER_NUMBER
    op_block = tokenizer.NUM_OPERATORS

    log_in_1, zero_in_1 = 2, 1
    log_in_2 = num_block + op_block + 2
    zero_in_2 = num_block + op_block + 1
    log_out = input_size + 2
    zero_out = input_size + 1

    in_logs = numpy.concatenate(
        [
            raw[raw[:, zero_in_1] == 0, log_in_1],
            raw[raw[:, zero_in_2] == 0, log_in_2],
        ]
    ).astype("float64")
    out_logs = raw[raw[:, zero_out] == 0, log_out].astype("float64")

    return {
        "mu_in": float(numpy.mean(in_logs)) if in_logs.size else 0.0,
        "sigma_in": float(numpy.std(in_logs)) if in_logs.size else 1.0,
        "mu_out": float(numpy.mean(out_logs)) if out_logs.size else 0.0,
        "sigma_out": float(numpy.std(out_logs)) if out_logs.size else 1.0,
    }


class ArithmeticDataset(Dataset):
    def __init__(self, path, input_size, output_size):
        dataframe = pandas.read_csv(path, header=None)
        raw_data = dataframe.values.astype("float32")

        input_columns = raw_data[:, :input_size]
        self.inputs = torch.from_numpy(input_columns)

        output_columns = raw_data[:, input_size : input_size + output_size]
        self.outputs = torch.from_numpy(output_columns)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.outputs[index]


class CalculatorMLP(nn.Module):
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
