import csv
import operator
import random

import tokenizer


ENTRY_COUNT = 100_000
MAX_EXPONENT = 3
CSV_FILENAME = "training_data.csv"


def create_entry():
    # Ensures that the result can always be represented
    max_input_exponent = MAX_EXPONENT - 1
    input_limit = 10**max_input_exponent

    while True:
        first_number = random.randrange(-input_limit, input_limit)
        second_number = random.randrange(-input_limit, input_limit)
        operator_index = random.randrange(tokenizer.NUM_OPERATORS)
        operator_function = tokenizer.OPERATORS[operator_index]

        if operator_function is operator.truediv and second_number == 0:
            continue

        result = operator_function(first_number, second_number)
        break

    tokens = []
    tokens.extend(tokenizer.tokenize_num(first_number))
    tokens.extend(tokenizer.tokenize_operator(operator_index))
    tokens.extend(tokenizer.tokenize_num(second_number))
    tokens.extend(tokenizer.tokenize_num(result))
    return tokens


def main():
    with open(CSV_FILENAME, "w", newline="") as file:
        writer = csv.writer(file)
        for _ in range(ENTRY_COUNT):
            writer.writerow(create_entry())


if __name__ == "__main__":
    main()
