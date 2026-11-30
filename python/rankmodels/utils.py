import numpy as np


def is_integer(value: object) -> bool:
    return isinstance(value, (int, np.integer))
