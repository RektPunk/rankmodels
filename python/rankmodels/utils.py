from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .constants import (
    FIT_REQUIRED,
    MAX_SEED,
    MISSING_RANKINGS,
    N_SAMPLES_ERROR,
    SEED_RANGE_ERROR,
    SEED_TYPE_ERROR,
)

Pair = tuple[str, str]


def is_integer(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, np.integer))


def check_fitted(fitted: bool, message: str = FIT_REQUIRED) -> None:
    if not fitted:
        raise RuntimeError(message)


def ranking_rows(
    rankings: Sequence[Sequence[str]], *, required: bool = True
) -> list[list[str]]:
    rows = [[str(item) for item in ranking] for ranking in rankings]
    if required and not rows:
        raise ValueError(MISSING_RANKINGS)
    return rows


def pair_rows(
    comparisons: Sequence[Sequence[str]], *, noun: str, missing: str
) -> list[Pair]:
    rows: list[Pair] = []
    for comparison in comparisons:
        try:
            first, second = comparison
        except (TypeError, ValueError) as error:
            raise ValueError(f"each comparison must be a pair of {noun}s") from error
        first, second = str(first), str(second)
        if first == second:
            raise ValueError(f"a {noun} cannot be compared with itself")
        rows.append((first, second))
    if not rows:
        raise ValueError(missing)
    return rows


def abilities_from_coefficients(
    coef_names: Sequence[str],
    coefficients: Sequence[float],
    std_errors: Sequence[float],
    names: Sequence[str],
    prefix: str,
) -> tuple[dict[str, float], dict[str, float]]:
    positions = {name: index for index, name in enumerate(coef_names)}
    abilities: dict[str, float] = {}
    errors: dict[str, float] = {}
    for name in names:
        label = f"{prefix}{name}"
        if label not in positions:
            abilities[name] = 0.0
            errors[name] = 0.0
            continue
        abilities[name] = float(coefficients[positions[label]])
        value = float(std_errors[positions[label]])
        errors[name] = value if np.isfinite(value) and value >= 0.0 else float("nan")
    return abilities, errors


def sample_args(n_samples: int, seed: int) -> tuple[int, int]:
    if not is_integer(n_samples) or n_samples < 0:
        raise ValueError(N_SAMPLES_ERROR)
    if not is_integer(seed):
        raise TypeError(SEED_TYPE_ERROR)
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(SEED_RANGE_ERROR)
    return int(n_samples), int(seed)


def mean_log_prob(values: NDArray[np.float64], message: str) -> float:
    if values.size == 0:
        raise ValueError(message)
    return float(values.mean())
