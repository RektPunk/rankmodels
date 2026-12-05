from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .constants import (
    DEFAULT_N_SAMPLES,
    DEFAULT_SEED,
    FIT_REQUIRED_EVALUATION,
    FIT_REQUIRED_SAMPLING,
    MISSING_RANKINGS,
)
from .rankmodels import (
    generalized_mallows_fit,
    generalized_mallows_log_prob,
    generalized_mallows_sample,
)
from .utils import check_fitted, mean_log_prob, ranking_rows, sample_args


class GeneralizedMallows:
    center: list[str]
    phi: list[float]
    log_likelihood: float
    n_items: int
    n_rankings: int
    _fitted: bool

    def __init__(self) -> None:
        self.center = []
        self.phi = []
        self.log_likelihood = float("nan")
        self.n_items = 0
        self.n_rankings = 0
        self._fitted = False

    def fit(self, rankings: Sequence[Sequence[str]]) -> Self:
        rows = ranking_rows(rankings)
        result = generalized_mallows_fit(rows)
        self.center = list(result.center)
        self.phi = list(result.phi)
        self.log_likelihood = float(result.log_likelihood)
        self.n_items = len(self.center)
        self.n_rankings = len(rows)
        self._fitted = True
        return self

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        check_fitted(self._fitted, FIT_REQUIRED_EVALUATION)
        rows = ranking_rows(rankings)
        return np.asarray(
            generalized_mallows_log_prob(rows, self.center, self.phi), dtype=float
        )

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        return mean_log_prob(self.log_prob(rankings), MISSING_RANKINGS)

    def sample(
        self, n_samples: int = DEFAULT_N_SAMPLES, *, seed: int = DEFAULT_SEED
    ) -> list[list[str]]:
        check_fitted(self._fitted, FIT_REQUIRED_SAMPLING)
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(r)
            for r in generalized_mallows_sample(
                self.center, self.phi, count, drawn_seed
            )
        ]
