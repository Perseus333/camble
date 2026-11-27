import math
import operator

OPERATORS = [operator.add, operator.sub, operator.mul, operator.truediv]
OPERATOR_SYMBOLS = ["+", "-", "*", "/"]
NUM_OPERATORS = len(OPERATORS)

# Number representation: [sign, log10|value|]
# Sign: +1 for positive, -1 for negative, 0 for zero.
# log10|value| is meaningless for zero; by convention it is 0.0 (log10(1)).
TOKENS_PER_NUMBER = 2

# Value of the sign neuron that means "the number is exactly zero".
# It sits halfway between the two finite signs, so rounding a model output
# (+1 for positive, -1 for negative) never lands on it.
ZERO_SIGN = 0.0


def tokenize_num(num):
    # Tokenizes the number as follows:
    # Number -5678 would be tokenized as: [-1, 3.752...]
    #     5678                              [+1, 3.752...]
    #        0                              [ 0, 0.0]
    # Sign (0: zero, +1: positive, -1: negative); log10 of the absolute value.
    if num == 0:
        return [ZERO_SIGN, 0.0]
    sign = 1 if num > 0 else -1
    log10_val = math.log10(abs(num))
    return [sign, log10_val]


def tokenize_operator(operator_index):
    tokens = [0] * NUM_OPERATORS
    tokens[operator_index] = 1
    return tokens


def detokenize_num(tokens):
    sign = tokens[0]
    if sign == 0:
        return 0
    log10_val = tokens[1]
    return sign * (10**log10_val)
