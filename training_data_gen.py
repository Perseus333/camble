import csv
import operator as op
import random as rnd
from decimal import ROUND_HALF_UP, Context, Decimal

entry_num = 100_000
exp_max = 3
mantissa_precision = 3
operators = [op.add, op.sub, op.mul, op.truediv]
csv_filename = "training_data.csv"


def tokenize_num(num):
    # Tokenizes the number as follows:
    # Number -5678 would be tokenized as: [0, 5, 6, 8, 3]
    # Sign (0: negative, 1: positive); 3 rounded mantissa; exponent base 10
    if num == 0:
        return [1, *([0] * mantissa_precision), 0]

    sign = 1 if num > 0 else 0

    ctx = Context(prec=mantissa_precision, rounding=ROUND_HALF_UP)
    dec = ctx.plus(Decimal(num))

    exp = dec.adjusted()
    mantissa = abs(dec.scaleb(-exp))

    # LLM Black magic
    digits = [int(c) for c in f"{mantissa:.{mantissa_precision - 1}f}" if c.isdigit()]
    return [sign, *digits, exp]


def tokenize_operator(operator_idx):
    num_ops = len(operators)
    operator_array = [0] * num_ops
    operator_array[operator_idx] = 1
    return operator_array


def create_entry():

    # Ensures that the result can always be represented
    max_input_exp = exp_max - 1
    num_ops = len(operators)

    while True:
        n1 = rnd.randrange(-(10**max_input_exp), 10**max_input_exp)
        n2 = rnd.randrange(-(10**max_input_exp), 10**max_input_exp)
        operator_idx = rnd.randrange(0, num_ops)
        operator = operators[operator_idx]
        if operator is op.truediv and n2 == 0:
            continue
        result = operator(n1, n2)
        break

    n1_tok = tokenize_num(n1)
    op_tok = tokenize_operator(operator_idx)
    n2_tok = tokenize_num(n2)
    result_tok = tokenize_num(result)

    entry = [*n1_tok, *op_tok, *n2_tok, *result_tok]

    return entry


def main():
    with open(csv_filename, "w", newline="") as f:
        writer = csv.writer(f)
        for _ in range(entry_num):
            writer.writerow(create_entry())


if __name__ == "__main__":
    main()
