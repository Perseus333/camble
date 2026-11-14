import csv
import math
import operator
import random

import tokenizer

MAX_EXPONENT = 9  # Eventually move to a common cfg file


def sample_magnitude(lo_exp, hi_exp):
    log_mag = random.uniform(lo_exp, hi_exp)
    return 10**log_mag


def create_entry():
    max_input_exponent = MAX_EXPONENT - 1
    lo = -max_input_exponent
    hi = max_input_exponent

    while True:
        first_number = random.choice([-1, 1]) * sample_magnitude(lo, hi)
        second_number = random.choice([-1, 1]) * sample_magnitude(lo, hi)
        operator_index = random.randrange(tokenizer.NUM_OPERATORS)
        operator_function = tokenizer.OPERATORS[operator_index]
        if operator_function is operator.truediv and second_number == 0:
            continue
        result = operator_function(first_number, second_number)
        if not (1e-18 < abs(result) < 1e18):
            continue
        break

    tokens = []
    tokens.extend(tokenizer.tokenize_num(first_number))
    tokens.extend(tokenizer.tokenize_operator(operator_index))
    tokens.extend(tokenizer.tokenize_num(second_number))
    tokens.extend(tokenizer.tokenize_num(result))
    return tokens


def create_dataset(csv_filename, entry_count):
    with open(csv_filename, "w", newline="") as file:
        writer = csv.writer(file)
        for _ in range(entry_count):
            writer.writerow(create_entry())


if __name__ == "__main__":
    create_dataset(csv_filename="training_data.csv", entry_count=100_000)
