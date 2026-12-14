from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .base import ComparisonModel
from .constants import COEF_PREFIX_PLAYER, DEFAULT_N_SAMPLES, DEFAULT_SEED
from .rankmodels import (
    bradley_terry_fit,
    bradley_terry_log_prob,
    bradley_terry_predict,
    bradley_terry_sample,
)
from .utils import (
    abilities_from_coefficients,
    mean_log_prob,
    pair_columns,
    pair_levels,
    pair_rows,
    prior_weights,
    sample_args,
)


class BradleyTerry(ComparisonModel):
    def fit(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimate player abilities from ``(first, second)`` comparisons."""
        rows = pair_rows(comparisons)
        levels = pair_levels(rows)
        outcomes = self.float_outcomes(y, len(rows))
        observation_weights = prior_weights(weights, len(rows))

        coef_names = [f"{COEF_PREFIX_PLAYER}{player}" for player in levels[:-1]]
        positions = {name: index for index, name in enumerate(coef_names)}
        left, right = pair_columns(rows, positions, COEF_PREFIX_PLAYER)
        result = bradley_terry_fit(
            left=left,
            right=right,
            y=outcomes,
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
        """Return the fitted probability that the first player wins."""
        left, right = self._pair_indices(comparisons)
        return np.asarray(
            bradley_terry_predict(self._coefficients, left, right), dtype=float
        )

    def log_prob(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> NDArray[np.float64]:
        """Return each comparison's fitted weighted Bernoulli log probability."""
        left, right = self._pair_indices(comparisons)
        outcomes = self.float_outcomes(y, len(left))
        observation_weights = prior_weights(weights, len(left))
        return np.asarray(
            bradley_terry_log_prob(
                self._coefficients, left, right, outcomes, observation_weights
            ),
            dtype=float,
        )

    def score(
        self,
        comparisons: Sequence[Sequence[str]],
        y: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> float:
        """Return the mean fitted log probability, including observation weights."""
        return mean_log_prob(self.log_prob(comparisons, y, weights))

    def sample(
        self,
        n_samples: int = DEFAULT_N_SAMPLES,
        *,
        seed: int = DEFAULT_SEED,
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Bradley-Terry distribution."""
        self.check_fitted()
        count, drawn_seed = sample_args(n_samples, seed)
        abilities = list(self.abilities.values())
        levels = list(self.abilities)
        return [
            list(ranking)
            for ranking in bradley_terry_sample(abilities, levels, count, drawn_seed)
        ]
