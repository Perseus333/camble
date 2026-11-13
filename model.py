import pandas
import torch
from torch import nn
from torch.utils.data import Dataset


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
