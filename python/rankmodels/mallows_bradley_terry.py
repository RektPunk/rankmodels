from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .base import Model
from .constants import DEFAULT_N_SAMPLES, DEFAULT_SEED, NEUTRAL_PROBABILITY
from .rankmodels import (
    mallows_bradley_terry_fit,
    mallows_bradley_terry_log_prob,
    mallows_bradley_terry_sample,
)
from .utils import mean_log_prob, pair_rows, prior_weights, ranking_rows, sample_args


class MallowsBradleyTerry(Model):
    items: list[str]
    abilities: dict[str, float]
    probabilities: dict[tuple[str, str], float]
    _index: dict[str, int]
    _matrix_cache: list[list[float]]
    _matrix_signature: tuple[tuple[tuple[str, str], float], ...] | None

    def __init__(self) -> None:
        super().__init__()
        self.items = []
        self.abilities = {}
        self.probabilities = {}
        self._index = {}
        self._matrix_cache = []
        self._matrix_signature = None

    def fit(
        self,
        rankings: Sequence[Sequence[str]],
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimate item abilities and Bradley-Terry pairwise probabilities from complete or top-k rankings."""
        rows = ranking_rows(rankings)
        observation_weights = prior_weights(weights, len(rows))
        result = mallows_bradley_terry_fit(rows, observation_weights)

        self.items = [str(item) for item in result.items]
        self._index = {item: index for index, item in enumerate(self.items)}
        self.abilities = {
            item: float(result.abilities[index])
            for index, item in enumerate(self.items)
        }
        matrix = result.probabilities
        self.probabilities = {}
        for first, first_item in enumerate(self.items):
            row = matrix[first]
            for second in range(first + 1, len(self.items)):
                value = float(row[second])
                second_item = self.items[second]
                self.probabilities[(first_item, second_item)] = value
                self.probabilities[(second_item, first_item)] = 1.0 - value
        self.log_likelihood = float(result.log_likelihood)
        self.n_items = len(self.items)
        self.n_rankings = int(result.n_rankings)
        self._matrix_signature = None
        self._fitted = True
        return self

    def _matrix(self) -> list[list[float]]:
        signature = tuple(
            sorted((pair, value) for pair, value in self.probabilities.items())
        )
        if signature == self._matrix_signature:
            return self._matrix_cache

        size = len(self.items)
        matrix = [[NEUTRAL_PROBABILITY] * size for _ in range(size)]
        for (first, second), value in self.probabilities.items():
            left = self._index[first]
            right = self._index[second]
            # Use the upper triangle as canonical and derive the reverse below.
            if left >= right:
                continue
            matrix[left][right] = value
            matrix[right][left] = 1.0 - value
        self._matrix_cache = matrix
        self._matrix_signature = signature
        return matrix

    def predict(self, comparisons: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return the fitted probability that the first item beats the second."""
        self.check_fitted()
        rows = pair_rows(comparisons)
        unknown = {item for pair in rows for item in pair} - set(self.items)
        if unknown:
            raise ValueError(f"unknown item '{min(unknown)}'")

        return np.asarray([self.probabilities[pair] for pair in rows], dtype=float)

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return each ranking's unnormalized pairwise log weight."""
        self.check_fitted()
        rows = ranking_rows(rankings)
        return np.asarray(
            mallows_bradley_terry_log_prob(rows, self.items, self._matrix()),
            dtype=float,
        )

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        """Return the mean unnormalized log weight of the rankings."""
        return mean_log_prob(self.log_prob(rankings))

    def sample(
        self,
        n_samples: int = DEFAULT_N_SAMPLES,
        *,
        seed: int = DEFAULT_SEED,
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Mallows-Bradley-Terry distribution."""
        self.check_fitted()
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(ranking)
            for ranking in mallows_bradley_terry_sample(
                self.items, self._matrix(), count, drawn_seed
            )
        ]
