from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .constants import (
    DEFAULT_N_SAMPLES,
    DEFAULT_SEED,
    FIT_REQUIRED,
    FIT_REQUIRED_SAMPLING,
    MISSING_RANKINGS,
    NEUTRAL_PROBABILITY,
)
from .rankmodels import (
    babington_smith_fit,
    babington_smith_log_prob,
    babington_smith_sample,
)
from .utils import check_fitted, mean_log_prob, ranking_rows, sample_args


class BabingtonSmith:
    """Babington-Smith model with one independent probability per item pair.

    ``log_prob`` returns the unnormalized pairwise log weight. ``sample`` draws
    from the corresponding normalized distribution: exact subset DP for small
    item sets and adjacent-swap MCMC for larger ones.
    """

    items: list[str]
    probabilities: dict[tuple[str, str], float]
    log_likelihood: float
    n_rankings: int
    _index: dict[str, int]
    _fitted: bool
    _matrix_cache: list[list[float]]
    _matrix_signature: tuple[tuple[tuple[str, str], float], ...] | None

    def __init__(self) -> None:
        self.items = []
        self.probabilities = {}
        self.log_likelihood = float("nan")
        self.n_rankings = 0
        self._index = {}
        self._fitted = False
        self._matrix_cache = []
        self._matrix_signature = None

    def fit(self, rankings: Sequence[Sequence[str]]) -> Self:
        """Estimate each pairwise probability from complete rankings."""
        rows = ranking_rows(rankings)
        result = babington_smith_fit(rows)

        self.items = [str(item) for item in result.items]
        self._index = {item: index for index, item in enumerate(self.items)}
        self.probabilities = {}
        for first in range(len(self.items)):
            for second in range(first + 1, len(self.items)):
                self.probabilities[(self.items[first], self.items[second])] = float(
                    result.probabilities[first][second]
                )
        self.log_likelihood = float(result.log_likelihood)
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
            matrix[left][right] = value
            matrix[right][left] = 1.0 - value
        self._matrix_cache = matrix
        self._matrix_signature = signature
        return matrix

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return each ranking's unnormalized pairwise log weight."""
        check_fitted(self._fitted, FIT_REQUIRED)
        rows = ranking_rows(rankings)
        return np.asarray(
            babington_smith_log_prob(rows, self.items, self._matrix()), dtype=float
        )

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        """Return the mean unnormalized log weight of the rankings."""
        return mean_log_prob(self.log_prob(rankings), MISSING_RANKINGS)

    def sample(
        self, n_samples: int = DEFAULT_N_SAMPLES, *, seed: int = DEFAULT_SEED
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Babington-Smith distribution."""
        check_fitted(self._fitted, FIT_REQUIRED_SAMPLING)
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(ranking)
            for ranking in babington_smith_sample(
                self.items, self._matrix(), count, drawn_seed
            )
        ]
