from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .rankmodels import (
    bradley_terry_fit,
    bradley_terry_log_prob,
    bradley_terry_predict,
    bradley_terry_sample,
)
from .utils import is_integer

Comparison = tuple[str, str]


def _comparison_rows(comparisons: Sequence[Sequence[str]]) -> list[Comparison]:
    rows: list[Comparison] = []
    for comparison in comparisons:
        try:
            first, second = comparison
        except (TypeError, ValueError) as error:
            raise ValueError("each comparison must be a pair of players") from error
        if first == second:
            raise ValueError("a player cannot be compared with itself")
        rows.append((str(first), str(second)))
    if not rows:
        raise ValueError("at least one comparison is required")
    return rows


def _vector(values: Sequence[float] | None, name: str, length: int) -> list[float]:
    if values is None:
        return [1.0] * length
    result = [float(value) for value in values]
    if len(result) != length:
        raise ValueError(f"{name} must have {length} entries")
    if any(not np.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain finite numbers")
    return result


def _levels(rows: Sequence[Comparison]) -> list[str]:
    return sorted({player for pair in rows for player in pair})


def _pair_columns(
    rows: Sequence[Comparison], positions: dict[str, int]
) -> tuple[list[int], list[int]]:
    baseline = len(positions)
    left = [positions.get(f"player:{first}", baseline) for first, _ in rows]
    right = [positions.get(f"player:{second}", baseline) for _, second in rows]
    return left, right


class BradleyTerry:
    coefficients: dict[str, float]
    abilities: dict[str, float]
    ability_se: dict[str, float]
    log_likelihood: float
    converged: bool
    _tol: float
    _max_iter: int
    _fitted: bool

    def __init__(self, *, tol: float = 1e-10, max_iter: int = 100) -> None:
        self._tol = float(tol)
        self._max_iter = int(max_iter)
        self.coefficients = {}
        self.abilities = {}
        self.ability_se = {}
        self.log_likelihood = float("nan")
        self.converged = False
        self._fitted = False

    def fit(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimates player abilities from ``(first, second)`` comparisons."""
        rows = _comparison_rows(comparisons)
        levels = _levels(rows)
        outcomes = _vector(y, "y", len(rows))
        if any(not 0.0 <= value <= 1.0 for value in outcomes):
            raise ValueError("y values must be in [0, 1]")
        prior_weights = _vector(weights, "weights", len(rows))
        if any(value < 0.0 for value in prior_weights):
            raise ValueError("weights must be non-negative")

        coef_names = [f"player:{player}" for player in levels[:-1]]
        positions = {name: index for index, name in enumerate(coef_names)}
        left, right = _pair_columns(rows, positions)
        result = bradley_terry_fit(
            left=left,
            right=right,
            y=outcomes,
            weights=prior_weights,
            levels=levels,
            tol=self._tol,
            max_iter=self._max_iter,
        )

        self.coefficients = {
            str(name): float(value)
            for name, value in zip(result.coef_names, result.coefficients, strict=True)
        }
        positions = {name: index for index, name in enumerate(self.coefficients)}
        self.abilities = {}
        self.ability_se = {}
        for player in (str(level) for level in result.levels):
            label = f"player:{player}"
            if label not in positions:
                self.abilities[player] = 0.0
                self.ability_se[player] = 0.0
                continue
            self.abilities[player] = self.coefficients[label]
            value = float(result.std_errors[positions[label]])
            self.ability_se[player] = (
                value if np.isfinite(value) and value >= 0.0 else float("nan")
            )
        self.log_likelihood = float(result.log_likelihood)
        self.converged = bool(result.converged)
        self._fitted = True
        return self

    def _pair_indices(
        self, comparisons: Sequence[Sequence[str]]
    ) -> tuple[list[int], list[int]]:
        if not self._fitted:
            raise RuntimeError("fit must be called before using the model")
        rows = _comparison_rows(comparisons)
        unknown = {player for pair in rows for player in pair} - set(self.abilities)
        if unknown:
            raise ValueError(f"unknown player '{min(unknown)}'")
        positions = {name: index for index, name in enumerate(self.coefficients)}
        return _pair_columns(rows, positions)

    def predict(self, comparisons: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return the fitted probability that the first player wins."""
        left, right = self._pair_indices(comparisons)
        coefficients = list(self.coefficients.values())
        return np.asarray(bradley_terry_predict(coefficients, left, right), dtype=float)

    def log_prob(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> NDArray[np.float64]:
        """Return each comparison's fitted Bernoulli log probability."""
        left, right = self._pair_indices(comparisons)
        coefficients = list(self.coefficients.values())
        outcomes = _vector(y, "y", len(left))
        prior_weights = _vector(weights, "weights", len(left))
        return np.asarray(
            bradley_terry_log_prob(coefficients, left, right, outcomes, prior_weights),
            dtype=float,
        )

    def score(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> float:
        """Return the mean fitted log probability."""
        log_probability = self.log_prob(comparisons, y, weights)
        if log_probability.size == 0:
            raise ValueError("comparisons must contain at least one comparison")
        return float(log_probability.mean())

    def sample(self, n_samples: int = 1, *, seed: int = 42) -> list[list[str]]:
        """Draw complete rankings from the fitted Bradley-Terry distribution."""
        if not self._fitted:
            raise RuntimeError("fit must be called before sampling rankings")
        if not is_integer(n_samples) or n_samples < 0:
            raise ValueError("n_samples must be a non-negative integer")
        if not is_integer(seed):
            raise TypeError("seed must be an integer")
        if not 0 <= seed < 2**64:
            raise ValueError("seed must be between 0 and 2**64 - 1")

        abilities = list(self.abilities.values())
        levels = list(self.abilities)
        return [
            list(ranking)
            for ranking in bradley_terry_sample(abilities, levels, int(n_samples), seed)
        ]
