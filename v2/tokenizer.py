import math
import operator

OPERATORS = [operator.add, operator.sub, operator.mul, operator.truediv]
OPERATOR_SYMBOLS = ["+", "-", "*", "/"]
NUM_OPERATORS = len(OPERATORS)

# Number representation: [sign (0/1), is_zero (0/1), log10|value|]
TOKENS_PER_NUMBER = 3


def tokenize_num(num):
    # Tokenizes the number as follows:
    # Number -5678 would be tokenized as: [0, 0, 3.752...]
    # Sign (0: negative, 1: positive); is_zero (0: nonzero, 1: zero);
    # log10 of the absolute value
    if num == 0:
        return [1, 1, 0.0]
    sign = 1 if num > 0 else 0
    log10_val = math.log10(abs(num))
    return [sign, 0, log10_val]


def tokenize_operator(operator_index):
    tokens = [0] * NUM_OPERATORS
    tokens[operator_index] = 1
    return tokens


def detokenize_num(tokens):
    is_zero = round(tokens[1]) == 1
    if is_zero:
        return 0
    sign = 1 if round(tokens[0]) == 1 else -1
    log10_val = tokens[2]
    return sign * (10**log10_val)
