from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .constants import (
    COEF_PREFIX_ITEM,
    DEFAULT_MAX_ITER,
    DEFAULT_N_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_TOL,
    FIT_REQUIRED_EVALUATION,
    FIT_REQUIRED_SAMPLING,
    MISSING_COMPARISONS,
    MISSING_RANKINGS,
)
from .rankmodels import (
    plackett_luce_fit,
    plackett_luce_log_prob,
    plackett_luce_predict,
    plackett_luce_sample,
)
from .utils import (
    abilities_from_coefficients,
    check_fitted,
    mean_log_prob,
    pair_rows,
    ranking_rows,
    sample_args,
)


class PlackettLuce:
    """Plackett-Luce model fitted from complete rankings."""

    coefficients: dict[str, float]
    abilities: dict[str, float]
    ability_se: dict[str, float]
    items: list[str]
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
        self.items = []
        self.log_likelihood = float("nan")
        self.converged = False
        self._fitted = False
        self._coefficients = []
        self._positions = {}

    def fit(self, rankings: Sequence[Sequence[str]]) -> Self:
        """Estimate item strengths from complete rankings."""
        rows = ranking_rows(rankings)
        result = plackett_luce_fit(rows, tol=self._tol, max_iter=self._max_iter)

        self.items = [str(item) for item in result.items]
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
            result.items,
            COEF_PREFIX_ITEM,
        )
        self.log_likelihood = float(result.log_likelihood)
        self.converged = bool(result.converged)
        self._fitted = True
        return self

    def _pair_indices(
        self, comparisons: Sequence[Sequence[str]]
    ) -> tuple[list[int], list[int]]:
        check_fitted(self._fitted, FIT_REQUIRED_EVALUATION)
        rows = pair_rows(comparisons, noun="item", missing=MISSING_COMPARISONS)
        unknown = {item for pair in rows for item in pair} - set(self.abilities)
        if unknown:
            raise ValueError("comparison contains an unknown item")
        baseline = len(self._positions)
        left = [
            self._positions.get(f"{COEF_PREFIX_ITEM}{first}", baseline)
            for first, _ in rows
        ]
        right = [
            self._positions.get(f"{COEF_PREFIX_ITEM}{second}", baseline)
            for _, second in rows
        ]
        return left, right

    def predict(self, comparisons: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return the probability that the first item beats the second."""
        left, right = self._pair_indices(comparisons)
        return np.asarray(
            plackett_luce_predict(self._coefficients, left, right), dtype=float
        )

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return the log probability of each ranking."""
        check_fitted(self._fitted, FIT_REQUIRED_EVALUATION)
        rows = ranking_rows(rankings)
        return np.asarray(
            plackett_luce_log_prob(rows, self._coefficients, self.items), dtype=float
        )

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        """Return the mean log probability of the rankings."""
        return mean_log_prob(self.log_prob(rankings), MISSING_RANKINGS)

    def sample(
        self, n_samples: int = DEFAULT_N_SAMPLES, *, seed: int = DEFAULT_SEED
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Plackett-Luce distribution."""
        check_fitted(self._fitted, FIT_REQUIRED_SAMPLING)
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(ranking)
            for ranking in plackett_luce_sample(
                self._coefficients, self.items, count, drawn_seed
            )
        ]
