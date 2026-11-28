import math
import operator

OPERATORS = [operator.add, operator.sub, operator.mul, operator.truediv]
OPERATOR_SYMBOLS = ["+", "-", "*", "/"]
NUM_OPERATORS = len(OPERATORS)

# Number representation: [sign (0/1), log10|value|].
# Sign: 1 for positive, 0 for negative. log10|value| carries the magnitude and
# is the only magnitude channel, so zero has no token here at all: it encodes
# as sign 1 with log10 = -inf. The repo previously carried a third
# `is_zero` flag so that zero was representable; it was removed, because zero
# is not in this model's domain (the training generator never emits a zero
# operand or a zero result, and the calculator refuses both). Do not
# reintroduce it — a head that is 0 on every row of the frozen reference sets
# only spends parameters and invites a second encoding drifting back in.
TOKENS_PER_NUMBER = 2

# log10 of the smallest magnitude the domain can reach. The generator clamps
# |result| above MIN_ABS_RESULT, so no real row can be below this.
LOG10_MIN = -30.0


def tokenize_num(num):
    # Tokenizes the number as follows:
    # Number -5678 would be tokenized as: [0, 3.752...]
    #     5678                              [1, 3.752...]
    #        0                              [1, -inf]
    # Sign (0: negative, 1: positive); log10 of the absolute value. Zero is
    # deliberately NOT representable: it decodes from its -inf log slot, and
    # every caller in this repo rejects that value before it ever reaches the
    # model.
    sign = 1 if num >= 0 else 0
    if num == 0:
        return [sign, float("-inf")]
    log10_val = math.log10(abs(num))
    return [sign, log10_val]


def tokenize_operator(operator_index):
    tokens = [0] * NUM_OPERATORS
    tokens[operator_index] = 1
    return tokens


def detokenize_num(tokens):
    """[sign, log10|value|] -> float.

    Returns a float (not always an int) because with no zero token the sign is
    no longer the only thing distinguishing 0 from -0: a log below LOG10_MIN
    is reported as +0.0, an honest "this is zero" that keeps a zero operand
    from decoding as a finite number with the wrong sign.
    """
    log10_val = tokens[1]
    if not math.isfinite(log10_val) or log10_val <= LOG10_MIN:
        return 0.0
    sign = 1 if round(tokens[0]) == 1 else -1
    return sign * (10**log10_val)
