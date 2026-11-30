from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .constants import (
    COEF_PREFIX_PLAYER,
    DEFAULT_MAX_ITER,
    DEFAULT_N_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_TOL,
    FIT_REQUIRED,
    FIT_REQUIRED_SAMPLING,
    MISSING_COMPARISONS,
    WEIGHTS_RANGE,
    Y_RANGE,
    Y_REQUIRED,
)
from .rankmodels import (
    bradley_terry_fit,
    bradley_terry_log_prob,
    bradley_terry_predict,
    bradley_terry_sample,
)
from .utils import (
    abilities_from_coefficients,
    check_fitted,
    mean_log_prob,
    pair_rows,
    sample_args,
)

Comparison = tuple[str, str]


def _vector(values: Sequence[float], name: str, length: int) -> list[float]:
    result = [float(value) for value in values]
    if len(result) != length:
        raise ValueError(f"{name} must have {length} entries")
    if any(not np.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain finite numbers")
    return result


def _outcomes(values: Sequence[float] | None, length: int) -> list[float]:
    if values is None:
        raise ValueError(Y_REQUIRED)
    result = _vector(values, "y", length)
    if any(not 0.0 <= value <= 1.0 for value in result):
        raise ValueError(Y_RANGE)
    return result


def _prior_weights(values: Sequence[float] | None, length: int) -> list[float]:
    if values is None:
        return [1.0] * length
    result = _vector(values, "weights", length)
    if any(value < 0.0 for value in result):
        raise ValueError(WEIGHTS_RANGE)
    return result


def _levels(rows: Sequence[Comparison]) -> list[str]:
    return sorted({player for pair in rows for player in pair})


def _pair_columns(
    rows: Sequence[Comparison], positions: dict[str, int]
) -> tuple[list[int], list[int]]:
    baseline = len(positions)
    left = [
        positions.get(f"{COEF_PREFIX_PLAYER}{first}", baseline) for first, _ in rows
    ]
    right = [
        positions.get(f"{COEF_PREFIX_PLAYER}{second}", baseline) for _, second in rows
    ]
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
    _coefficients: list[float]
    _positions: dict[str, int]

    def __init__(
        self, *, tol: float = DEFAULT_TOL, max_iter: int = DEFAULT_MAX_ITER
    ) -> None:
        self._tol = float(tol)
        self._max_iter = int(max_iter)
        self.coefficients = {}
        self.abilities = {}
        self.ability_se = {}
        self.log_likelihood = float("nan")
        self.converged = False
        self._fitted = False
        self._coefficients = []
        self._positions = {}

    def fit(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimate player abilities from ``(first, second)`` comparisons."""
        rows = pair_rows(comparisons, noun="player", missing=MISSING_COMPARISONS)
        levels = _levels(rows)
        outcomes = _outcomes(y, len(rows))
        prior_weights = _prior_weights(weights, len(rows))

        coef_names = [f"{COEF_PREFIX_PLAYER}{player}" for player in levels[:-1]]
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
        self._coefficients = list(self.coefficients.values())
        self._positions = {name: index for index, name in enumerate(self.coefficients)}
        self.abilities, self.ability_se = abilities_from_coefficients(
            result.coef_names,
            result.coefficients,
            result.std_errors,
            result.levels,
            COEF_PREFIX_PLAYER,
        )
        self.log_likelihood = float(result.log_likelihood)
        self.converged = bool(result.converged)
        self._fitted = True
        return self

    def _pair_indices(
        self, comparisons: Sequence[Sequence[str]]
    ) -> tuple[list[int], list[int]]:
        check_fitted(self._fitted, FIT_REQUIRED)
        rows = pair_rows(comparisons, noun="player", missing=MISSING_COMPARISONS)
        unknown = {player for pair in rows for player in pair} - set(self.abilities)
        if unknown:
            raise ValueError(f"unknown player '{min(unknown)}'")
        return _pair_columns(rows, self._positions)

    def predict(self, comparisons: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return the fitted probability that the first player wins."""
        left, right = self._pair_indices(comparisons)
        return np.asarray(
            bradley_terry_predict(self._coefficients, left, right), dtype=float
        )

    def log_prob(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> NDArray[np.float64]:
        """Return each comparison's fitted weighted Bernoulli log probability."""
        left, right = self._pair_indices(comparisons)
        outcomes = _outcomes(y, len(left))
        prior_weights = _prior_weights(weights, len(left))
        return np.asarray(
            bradley_terry_log_prob(
                self._coefficients, left, right, outcomes, prior_weights
            ),
            dtype=float,
        )

    def score(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> float:
        """Return the mean fitted log probability, including observation weights."""
        return mean_log_prob(
            self.log_prob(comparisons, y, weights), MISSING_COMPARISONS
        )

    def sample(
        self,
        n_samples: int = DEFAULT_N_SAMPLES,
        *,
        seed: int = DEFAULT_SEED,
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Bradley-Terry distribution."""
        check_fitted(self._fitted, FIT_REQUIRED_SAMPLING)
        count, drawn_seed = sample_args(n_samples, seed)
        abilities = list(self.abilities.values())
        levels = list(self.abilities)
        return [
            list(ranking)
            for ranking in bradley_terry_sample(abilities, levels, count, drawn_seed)
        ]
