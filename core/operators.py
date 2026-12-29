OPERATORS = {
    "RIGHT_OF": {"fn": lambda a, b: a > b, "arity": 2},
    "ORDERING": {"fn": lambda a, b, c: abs(b - a) < abs(c - a), "arity": 3},
}

PHASES = ("train", "finetune")
