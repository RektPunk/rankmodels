from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .base import Model
from .constants import DEFAULT_N_SAMPLES, DEFAULT_SEED
from .rankmodels import (
    mallows_hamming_fit,
    mallows_hamming_log_prob,
    mallows_hamming_sample,
)
from .utils import mean_log_prob, prior_weights, ranking_rows, sample_args


class MallowsHamming(Model):
    center: list[str]
    phi: float
    distance: float

    def __init__(self) -> None:
        super().__init__()
        self.center = []
        self.phi = float("nan")
        self.distance = 0.0

    def fit(
        self,
        rankings: Sequence[Sequence[str]],
        weights: Sequence[float] | None = None,
    ) -> Self:
        """Estimate the central ranking and dispersion from complete rankings."""
        rows = ranking_rows(rankings)
        observation_weights = prior_weights(weights, len(rows))
        result = mallows_hamming_fit(rows, observation_weights)
        self.center = list(result.center)
        self.phi = float(result.phi)
        self.distance = float(result.distance)
        self.log_likelihood = float(result.log_likelihood)
        self.n_items = len(self.center)
        self.n_rankings = len(rows)
        self._fitted = True

        return self

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return each ranking's fitted log probability in the input order."""
        self.check_fitted()
        rows = ranking_rows(rankings)
        return np.asarray(
            mallows_hamming_log_prob(rows, self.center, self.phi), dtype=float
        )

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        """Return mean log probability, following estimator score conventions."""
        return mean_log_prob(self.log_prob(rankings))

    def sample(
        self,
        n_samples: int = DEFAULT_N_SAMPLES,
        *,
        seed: int = DEFAULT_SEED,
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Hamming Mallows distribution."""
        self.check_fitted()
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(ranking)
            for ranking in mallows_hamming_sample(
                self.center, self.phi, count, drawn_seed
            )
        ]
