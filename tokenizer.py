import operator

from decimal import ROUND_HALF_UP, Context, Decimal


OPERATORS = [operator.add, operator.sub, operator.mul, operator.truediv]
OPERATOR_SYMBOLS = ["+", "-", "*", "/"]
NUM_OPERATORS = len(OPERATORS)
MANTISSA_PRECISION = 3


def tokenize_num(num):
    # Tokenizes the number as follows:
    # Number -5678 would be tokenized as: [0, 5, 6, 8, 3]
    # Sign (0: negative, 1: positive); 3 rounded mantissa; exponent base 10
    if num == 0:
        tokens = [1]
        for _ in range(MANTISSA_PRECISION + 1):
            tokens.append(0)
        return tokens

    if num > 0:
        sign = 1
    else:
        sign = 0

    context = Context(prec=MANTISSA_PRECISION, rounding=ROUND_HALF_UP)
    decimal_num = context.plus(Decimal(num))
    exponent = decimal_num.adjusted()
    mantissa = abs(decimal_num.scaleb(-exponent))

    formatted = f"{mantissa:.{MANTISSA_PRECISION - 1}f}"
    digits = []
    for character in formatted:
        if character.isdigit():
            digits.append(int(character))

    tokens = [sign]
    for digit in digits:
        tokens.append(digit)
    tokens.append(exponent)
    return tokens


def tokenize_operator(operator_index):
    tokens = []
    for _ in range(NUM_OPERATORS):
        tokens.append(0)
    tokens[operator_index] = 1
    return tokens


def detokenize_num(tokens):
    if tokens[0] == 1:
        sign = 1
    else:
        sign = -1

    digits = []
    for position in range(1, MANTISSA_PRECISION + 1):
        digits.append(tokens[position])

    exponent = tokens[-1]

    digit_value = 0
    for digit in digits:
        digit_value = digit_value * 10 + digit

    shift = exponent - (MANTISSA_PRECISION - 1)
    return sign * digit_value * (10**shift)
