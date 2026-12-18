from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .base import Model
from .constants import DEFAULT_N_SAMPLES, DEFAULT_SEED
from .rankmodels import (
    generalized_mallows_fit,
    generalized_mallows_log_prob,
    generalized_mallows_sample,
)
from .utils import mean_log_prob, prior_weights, ranking_rows, sample_args


class GeneralizedMallows(Model):
    center: list[str]
    phi: list[float]

    def __init__(self) -> None:
        super().__init__()
        self.center = []
        self.phi = []

    def fit(
        self,
        rankings: Sequence[Sequence[str]],
        weights: Sequence[float] | None = None,
    ) -> Self:
        rows = ranking_rows(rankings)
        observation_weights = prior_weights(weights, len(rows))
        result = generalized_mallows_fit(rows, observation_weights)
        self.center = list(result.center)
        self.phi = list(result.phi)
        self.log_likelihood = float(result.log_likelihood)
        self.n_items = len(self.center)
        self.n_rankings = len(rows)
        self._fitted = True
        return self

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        self.check_fitted()
        rows = ranking_rows(rankings)
        return np.asarray(
            generalized_mallows_log_prob(rows, self.center, self.phi), dtype=float
        )

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        return mean_log_prob(self.log_prob(rankings))

    def sample(
        self, n_samples: int = DEFAULT_N_SAMPLES, *, seed: int = DEFAULT_SEED
    ) -> list[list[str]]:
        self.check_fitted()
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(r)
            for r in generalized_mallows_sample(
                self.center, self.phi, count, drawn_seed
            )
        ]
