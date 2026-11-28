"""Decoding helpers shared by training and evaluation."""

import numpy
import pandas
import torch

import tokenizer
from tokenizer import LOG10_MIN

# Log neuron value with the largest |value|: 10**LOG_CLIP. Must stay above
# every log10 a row can carry, so a finite prediction is never clamped.
LOG_CLIP = 30.0


def tokens_from_vector(vector):
    """Decodes a [sign, log10|value|] pair.

    The sign is a continuous head on a classification task, so it is ROUNDED
    to 0/1 rather than scaled: a head at 0.4 means "negative", and a head at
    0.6 means "positive". Scaling instead would silently shrink every decoded
    magnitude by the sign head and show up as error the model did not make.
    log10 is kept as a float and clamped to +-LOG_CLIP so decoding can never
    produce inf. The bottom of that clamp is the repo's smallest domain
    magnitude, and it is what makes zero unrepresentable: a model output at or
    below it decodes to exactly zero, which every caller rejects.
    """
    sign_value = float(round(float(vector[0])))
    log10_value = min(LOG_CLIP, max(LOG10_MIN, float(vector[1])))
    return [sign_value, log10_value]


def decode_number(vector):
    """[sign, log10|value|] -> float, using the metric's rounding."""
    return tokenizer.detokenize_num(tokens_from_vector(vector))


def split_input(input_vector):
    tokens_per_number = tokenizer.TOKENS_PER_NUMBER

    first_number_tokens = tokens_from_vector(input_vector[:tokens_per_number])

    operator_start = tokens_per_number
    operator_end = operator_start + tokenizer.NUM_OPERATORS
    operator_tokens = input_vector[operator_start:operator_end]
    operator_index = int(operator_tokens.argmax())

    second_number_start = operator_end
    second_number_end = second_number_start + tokens_per_number
    second_number_slice = input_vector[second_number_start:second_number_end]
    second_number_tokens = tokens_from_vector(second_number_slice)

    return first_number_tokens, operator_index, second_number_tokens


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


def standardize_inputs(inputs, stats):
    """Standardize the log neurons of an input batch.

    With TOKENS_PER_NUMBER = 2 the layout is
    [A.sign, A.log, op0..op3, B.sign, B.log], so the two log columns are
    1 and TOKENS_PER_NUMBER + NUM_OPERATORS + 1.
    """
    x = inputs.clone()
    pos_1 = 1
    pos_2 = tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS + 1
    x[..., pos_1] = (x[..., pos_1] - stats["mu_in"]) / stats["sigma_in"]
    x[..., pos_2] = (x[..., pos_2] - stats["mu_in"]) / stats["sigma_in"]
    return x


def load_csv(path, nrows=None):
    """Read a token CSV as float32 in the 2-token layout.

    Returns (raw, n_columns). The layout is 10 columns:
    [A(2), op(4), B(2), result(2)].
    """
    raw = pandas.read_csv(path, header=None, nrows=nrows).values.astype("float32")
    expected = 2 * tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS
    expected += tokenizer.TOKENS_PER_NUMBER
    if raw.shape[1] != expected:
        raise ValueError(
            f"{path}: expected {expected} columns "
            f"([A(2), op(4), B(2), result(2)]), got {raw.shape[1]}"
        )
    return raw, raw.shape[1]


def compute_stats(path, input_size, output_size, nrows=None):
    """Standardization stats for the log neurons, computed on training data only.

    Every row is a finite nonzero row by construction, so there is nothing to
    exclude. The check below is the guard that used to be the zero filter: if
    a zero ever reached a CSV it would sit at log10 = -inf and would poison
    the mean, so it fails loudly instead.
    """
    raw, n_columns = load_csv(path, nrows=nrows)

    num_block = tokenizer.TOKENS_PER_NUMBER
    op_block = tokenizer.NUM_OPERATORS

    first = raw[:, :num_block]
    second = raw[:, num_block + op_block : num_block + op_block + num_block]
    result = raw[:, input_size : input_size + output_size]

    in_logs = numpy.concatenate([first[:, 1], second[:, 1]]).astype("float64")
    out_logs = result[:, 1].astype("float64")

    if not numpy.isfinite(in_logs).all() or not numpy.isfinite(out_logs).all():
        raise ValueError(f"{path}: non-finite log neuron — a zero slipped in")

    return {
        "mu_in": float(numpy.mean(in_logs)) if in_logs.size else 0.0,
        "sigma_in": float(numpy.std(in_logs)) if in_logs.size else 1.0,
        "mu_out": float(numpy.mean(out_logs)) if out_logs.size else 0.0,
        "sigma_out": float(numpy.std(out_logs)) if out_logs.size else 1.0,
        "columns": int(n_columns),
    }


class ArithmeticDataset(torch.utils.data.Dataset):
    """Token rows -> (input vector, target vector), standardizing on the fly.

    Standardization happens here rather than in the training loop so that the
    cost rides on the DataLoader workers instead of the training thread.
    """

    def __init__(self, path, input_size, output_size, stats=None, nrows=None):
        raw, n_columns = load_csv(path, nrows=nrows)
        self.inputs = torch.from_numpy(raw[:, :input_size].copy())
        self.outputs = torch.from_numpy(
            raw[:, input_size : input_size + output_size].copy()
        )
        self.stats = stats
        self.n_columns = n_columns

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        x = self.inputs[index]
        y = self.outputs[index]
        if self.stats is not None:
            x = standardize_inputs(x, self.stats)
            y = standardize_targets(y, self.stats)
        return x, y


def standardize_targets(targets, stats):
    """Standardize the log neuron of a target batch."""
    y = targets.clone()
    y[..., 1] = (y[..., 1] - stats["mu_out"]) / stats["sigma_out"]
    return y


def unstandardize_output(outputs, stats):
    """Inverse of standardize_targets. Apply to a model output batch."""
    y = outputs.clone()
    y[..., 1] = y[..., 1] * stats["sigma_out"] + stats["mu_out"]
    return y
