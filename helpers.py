"""Decoding helpers shared by training and evaluation."""

import tokenizer


def tokens_from_vector(vector):
    """Decodes a 3-vector [sign, is_zero, log10|value|].

    Sign and is_zero are rounded to 0/1; log10 is kept as a float.
    """
    tokens = [float(value) for value in vector]
    tokens[0] = max(0.0, min(1.0, round(tokens[0])))  # sign bit
    tokens[1] = max(0.0, min(1.0, round(tokens[1])))  # is_zero bit
    # tokens[2] is the log10 value, left continuous
    return tokens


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
    """Standardize the log neurons of an input batch."""
    x = inputs.clone()
    pos_1 = 2
    pos_2 = tokenizer.TOKENS_PER_NUMBER + tokenizer.NUM_OPERATORS + 2
    x[..., pos_1] = (x[..., pos_1] - stats["mu_in"]) / stats["sigma_in"]
    x[..., pos_2] = (x[..., pos_2] - stats["mu_in"]) / stats["sigma_in"]
    return x


def standardize_targets(targets, stats):
    """Standardize the log neuron of a target batch."""
    y = targets.clone()
    y[..., 2] = (y[..., 2] - stats["mu_out"]) / stats["sigma_out"]
    return y


def unstandardize_output(outputs, stats):
    """Inverse of standardize_targets. Apply to a model output batch."""
    y = outputs.clone()
    y[..., 2] = y[..., 2] * stats["sigma_out"] + stats["mu_out"]
    return y
