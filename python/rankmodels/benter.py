from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .base import Model
from .constants import DEFAULT_MAX_ITER, DEFAULT_N_SAMPLES, DEFAULT_SEED, DEFAULT_TOL
from .rankmodels import (
    benter_fit,
    benter_log_prob,
    benter_predict,
    benter_sample,
)
from .utils import (
    abilities_from_coefficients,
    mean_log_prob,
    pair_columns,
    pair_rows,
    prior_weights,
    ranking_rows,
    sample_args,
)


class Benter(Model):
    coefficients: dict[str, float]
    abilities: dict[str, float]
    ability_se: dict[str, float]
    damping: list[float]
    damping_se: list[float]
    converged: bool
    items: list[str]
    _tol: float
    _max_iter: int
    _coefficients: list[float]
    _positions: dict[str, int]

    def __init__(
        self,
        *,
        tol: float = DEFAULT_TOL,
        max_iter: int = DEFAULT_MAX_ITER,
    ) -> None:
        super().__init__()
        self._tol = float(tol)
        self._max_iter = int(max_iter)
        self.coefficients = {}
        self.abilities = {}
        self.ability_se = {}
        self.damping = []
        self.damping_se = []
        self.converged = False
        self.items = []
        self._coefficients = []
        self._positions = {}

    def fit(
        self,
        rankings: Sequence[Sequence[str]],
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimate item strengths and rank-stage damping from rankings."""
        rows = ranking_rows(rankings)
        observation_weights = prior_weights(weights, len(rows))
        result = benter_fit(
            rows, observation_weights, tol=self._tol, max_iter=self._max_iter
        )

        self.items = [str(item) for item in result.items]
        coef_names = self.items[:-1]
        self.coefficients = {
            str(name): float(value)
            for name, value in zip(coef_names, result.coefficients, strict=True)
        }
        self.abilities, self.ability_se = abilities_from_coefficients(
            coef_names,
            result.coefficients,
            result.std_errors,
            result.items,
        )
        self.damping = [float(value) for value in result.damping]
        self.damping_se = [float(value) for value in result.damping_se]
        self.log_likelihood = float(result.log_likelihood)
        self.converged = bool(result.converged)
        self.n_items = len(self.items)
        self.n_rankings = len(rows)
        self._coefficients = list(self.coefficients.values())
        self._positions = {name: index for index, name in enumerate(self.coefficients)}
        self._fitted = True
        return self

    def _pair_indices(
        self, comparisons: Sequence[Sequence[str]]
    ) -> tuple[list[int], list[int]]:
        self.check_fitted()
        rows = pair_rows(comparisons)
        unknown = {item for pair in rows for item in pair} - set(self.abilities)
        if unknown:
            raise ValueError("comparison contains an unknown item")
        return pair_columns(rows, self._positions)

    def predict(self, comparisons: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return the stage-one probability that the first item beats the second."""
        left, right = self._pair_indices(comparisons)
        return np.asarray(benter_predict(left, right, self._coefficients), dtype=float)

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return the log probability of each ranking."""
        self.check_fitted()
        rows = ranking_rows(rankings)
        return np.asarray(
            benter_log_prob(rows, self.items, self._coefficients, self.damping),
            dtype=float,
        )

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        """Return the mean log probability of the rankings."""
        return mean_log_prob(self.log_prob(rankings))

    def sample(
        self,
        n_samples: int = DEFAULT_N_SAMPLES,
        *,
        seed: int = DEFAULT_SEED,
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Benter distribution."""
        self.check_fitted()
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(ranking)
            for ranking in benter_sample(
                self.items, self._coefficients, self.damping, count, drawn_seed
            )
        ]
