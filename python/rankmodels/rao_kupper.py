from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .constants import (
    COEF_PREFIX_PLAYER,
    DEFAULT_MAX_ITER,
    DEFAULT_TOL,
    FIT_REQUIRED_EVALUATION,
    MISSING_COMPARISONS,
    OUTCOME_RANGE,
)
from .rankmodels import rao_kupper_fit, rao_kupper_log_prob, rao_kupper_predict
from .utils import (
    abilities_from_coefficients,
    check_fitted,
    is_integer,
    mean_log_prob,
    pair_columns,
    pair_levels,
    pair_rows,
    prior_weights,
)


def _outcomes(values: Sequence[int], length: int) -> list[int]:
    result = list(values)
    if len(result) != length:
        raise ValueError(f"outcome must have {length} entries")
    if any(not is_integer(value) or int(value) not in (-1, 0, 1) for value in result):
        raise ValueError(OUTCOME_RANGE)
    return [int(value) for value in result]


class RaoKupper:
    coefficients: dict[str, float]
    abilities: dict[str, float]
    ability_se: dict[str, float]
    tie_parameter: float
    tie_parameter_se: float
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
        self.tie_parameter = float("nan")
        self.tie_parameter_se = float("nan")
        self.log_likelihood = float("nan")
        self.converged = False
        self._fitted = False
        self._coefficients = []
        self._positions = {}

    def fit(
        self,
        comparisons: Sequence[Sequence[str]],
        outcome: Sequence[int],
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimate player abilities and the tie parameter from comparisons."""
        rows = pair_rows(comparisons, noun="player", missing=MISSING_COMPARISONS)
        levels = pair_levels(rows)
        outcomes = _outcomes(outcome, len(rows))
        observation_weights = prior_weights(weights, len(rows))

        coef_names = [f"{COEF_PREFIX_PLAYER}{player}" for player in levels[:-1]]
        positions = {name: index for index, name in enumerate(coef_names)}
        left, right = pair_columns(rows, positions, COEF_PREFIX_PLAYER)
        result = rao_kupper_fit(
            left=left,
            right=right,
            outcome=outcomes,
            weights=observation_weights,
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
        self.tie_parameter = float(result.tie_parameter)
        self.tie_parameter_se = float(result.tie_parameter_se)
        self.log_likelihood = float(result.log_likelihood)
        self.converged = bool(result.converged)
        self._fitted = True
        return self

    def _pair_indices(
        self, comparisons: Sequence[Sequence[str]]
    ) -> tuple[list[int], list[int]]:
        check_fitted(self._fitted, FIT_REQUIRED_EVALUATION)
        rows = pair_rows(comparisons, noun="player", missing=MISSING_COMPARISONS)
        unknown = {player for pair in rows for player in pair} - set(self.abilities)
        if unknown:
            raise ValueError(f"unknown player '{min(unknown)}'")
        return pair_columns(rows, self._positions, COEF_PREFIX_PLAYER)

    def predict(self, comparisons: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return fitted probabilities for first, tie, and second."""
        left, right = self._pair_indices(comparisons)
        first, tie, second = rao_kupper_predict(
            self._coefficients, self.tie_parameter, left, right
        )
        return np.column_stack([first, tie, second])

    def log_prob(
        self,
        comparisons: Sequence[Sequence[str]],
        outcome: Sequence[int],
        weights: Sequence[float] | None = None,
    ) -> NDArray[np.float64]:
        """Return each comparison's fitted weighted log probability."""
        left, right = self._pair_indices(comparisons)
        outcomes = _outcomes(outcome, len(left))
        observation_weights = prior_weights(weights, len(left))
        return np.asarray(
            rao_kupper_log_prob(
                self._coefficients,
                self.tie_parameter,
                left,
                right,
                outcomes,
                observation_weights,
            ),
            dtype=float,
        )

    def score(
        self,
        comparisons: Sequence[Sequence[str]],
        outcome: Sequence[int],
        weights: Sequence[float] | None = None,
    ) -> float:
        """Return the mean fitted log probability, including observation weights."""
        return mean_log_prob(
            self.log_prob(comparisons, outcome, weights), MISSING_COMPARISONS
        )
