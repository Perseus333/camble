"""Decoding helpers shared by training and evaluation."""

import numpy
import pandas
import torch

import tokenizer

# Sign neuron value with the largest |value|: 10**LOG_CLIP. Must stay above
# every log10 a row can carry, so a positive sign never gets clamped to zero.
LOG_CLIP = 30.0


def tokens_from_vector(vector):
    """Decodes a [sign, log10|value|] pair.

    The sign head is continuous, so it is binarised to -1 or +1 (and to 0 only
    when it lands exactly on 0.0, which training never produces). Binarising
    matters: a sign of -0.9995 would otherwise shrink the decoded magnitude by
    0.05% and show up as error the model did not make. log10 is kept as a float
    and clamped to +-LOG_CLIP so decoding can never produce inf.
    """
    raw_sign = float(vector[0])
    log10_value = min(LOG_CLIP, max(-LOG_CLIP, float(vector[1])))
    sign_value = 0.0 if raw_sign == 0.0 else (1.0 if raw_sign > 0.0 else -1.0)
    return [sign_value, log10_value]


def decode_number(vector):
    """[sign, log10|value|] -> float, using the same rounding as the metric."""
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
    [A.sign, A.log, op0..op3, B.sign, B.log], so the two log columns are 1 and
    TOKENS_PER_NUMBER + NUM_OPERATORS + 1 = 7.
    """
    x = inputs.clone()
    pos_1 = 1
    pos_2 = tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS + 1
    x[..., pos_1] = (x[..., pos_1] - stats["mu_in"]) / stats["sigma_in"]
    x[..., pos_2] = (x[..., pos_2] - stats["mu_in"]) / stats["sigma_in"]
    return x


def load_csv(path, nrows=None):
    """Read a token CSV as float32 in the current layout, dropping is_zero.

    Returns (raw, n_columns). Two layouts exist:

        legacy  13 cols: [A(3), op(4), B(3), result(3)]   is_zero of A=1, B=8, result=11
        current 10 cols: [A(2), op(4), B(2), result(2)]

    The is_zero flags carry no information for this project (the generator
    rejects zero operands, and rejects results with |r| <= 1e-18, so no row is
    ever zero) and a number's zero-ness is now read off its sign neuron, which
    is dropped to 0. Every is_zero column is therefore removed.
    """
    raw = pandas.read_csv(path, header=None, nrows=nrows).values.astype("float32")
    num_block = tokenizer.TOKENS_PER_NUMBER
    op_block = tokenizer.NUM_OPERATORS
    current_columns = 2 * num_block + op_block + num_block

    if raw.shape[1] == current_columns:
        return raw, raw.shape[1]

    legacy_num_block = num_block + 1  # the old number triple carried is_zero
    legacy_columns = 2 * legacy_num_block + op_block + legacy_num_block
    if raw.shape[1] != legacy_columns:
        raise ValueError(
            f"{path}: expected {current_columns} columns in the current format "
            f"or {legacy_columns} in the legacy one, got {raw.shape[1]}"
        )

    # Delete from the right so the earlier indices stay valid. All three
    # is_zero columns go: the generator never produced a zero operand or a
    # zero result, so they are constant 0 and carry no information.
    result_block = 2 * legacy_num_block + op_block
    raw = numpy.delete(raw, result_block + 1, axis=1)  # result is_zero
    raw = numpy.delete(raw, legacy_num_block + op_block + 1, axis=1)  # B is_zero
    raw = numpy.delete(raw, 1, axis=1)  # A is_zero
    return raw, raw.shape[1]


def result_is_zero(raw, input_size):
    """Boolean mask of rows whose stored result is zero.

    Only the old 13-column format could mark this; in the current format the
    column is gone and the answer is always False.
    """
    column = input_size + 1
    if raw.shape[1] > column:
        return raw[:, column] == 1
    return numpy.zeros(len(raw), dtype=bool)


def compute_stats(path, input_size, output_size, nrows=None):
    """Standardization stats for the log neurons, computed on training data only.

    Zero rows are excluded: their log neuron is a placeholder, and it must not
    pull the mean or inflate the std.
    """
    raw, n_columns = load_csv(path, nrows=nrows)

    num_block = tokenizer.TOKENS_PER_NUMBER
    op_block = tokenizer.NUM_OPERATORS

    first = raw[:, :num_block]
    second = raw[:, num_block + op_block : num_block + op_block + num_block]
    result = raw[:, input_size : input_size + output_size]

    in_logs = numpy.concatenate(
        [first[first[:, 0] != 0, 1], second[second[:, 0] != 0, 1]]
    ).astype("float64")
    out_logs = result[result[:, 0] != 0, 1].astype("float64")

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
