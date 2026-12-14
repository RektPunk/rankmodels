from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .base import TieComparisonModel
from .constants import COEF_PREFIX_PLAYER
from .rankmodels import rao_kupper_fit, rao_kupper_log_prob, rao_kupper_predict
from .utils import (
    abilities_from_coefficients,
    mean_log_prob,
    pair_columns,
    pair_levels,
    pair_rows,
    prior_weights,
)


class RaoKupper(TieComparisonModel):
    def fit(
        self,
        comparisons: Sequence[Sequence[str]],
        outcome: Sequence[int],
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimate player abilities and the tie parameter from comparisons."""
        rows = pair_rows(comparisons)
        levels = pair_levels(rows)
        outcomes = self.int_outcomes(outcome, len(rows))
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
        self.n_items = len(levels)
        self.n_rankings = len(rows)
        self._fitted = True
        return self

    def _pair_indices(
        self, comparisons: Sequence[Sequence[str]]
    ) -> tuple[list[int], list[int]]:
        self.check_fitted()
        rows = pair_rows(comparisons)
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
        outcomes = self.int_outcomes(outcome, len(left))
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
        return mean_log_prob(self.log_prob(comparisons, outcome, weights))
