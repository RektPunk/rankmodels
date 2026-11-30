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
from .rankmodels import mallows_fit, mallows_log_prob, mallows_sample
from .utils import check_fitted, mean_log_prob, ranking_rows, sample_args


class Mallows:
    center: list[str]
    phi: float
    distance: int
    log_likelihood: float
    n_items: int
    n_rankings: int
    _fitted: bool

    def __init__(self) -> None:
        self.center = []
        self.phi = float("nan")
        self.distance = 0
        self.log_likelihood = float("nan")
        self.n_items = 0
        self.n_rankings = 0
        self._fitted = False

    def fit(self, rankings: Sequence[Sequence[str]]) -> Self:
        """Estimate the central ranking and dispersion from complete rankings."""
        rows = ranking_rows(rankings)
        result = mallows_fit(rows)
        self.center = list(result.center)
        self.phi = float(result.phi)
        self.distance = int(result.distance)
        self.log_likelihood = float(result.log_likelihood)
        self.n_items = len(self.center)
        self.n_rankings = len(rows)
        self._fitted = True

        return self

    def log_prob(self, rankings: Sequence[Sequence[str]]) -> NDArray[np.float64]:
        """Return each ranking's fitted log probability in the input order."""
        check_fitted(self._fitted, FIT_REQUIRED_EVALUATION)
        rows = ranking_rows(rankings)
        return np.asarray(mallows_log_prob(rows, self.center, self.phi), dtype=float)

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        """Return mean log probability, following estimator score conventions."""
        return mean_log_prob(self.log_prob(rankings), MISSING_RANKINGS)

    def sample(
        self, n_samples: int = DEFAULT_N_SAMPLES, *, seed: int = DEFAULT_SEED
    ) -> list[list[str]]:
        """Draw complete rankings from the fitted Mallows distribution."""
        check_fitted(self._fitted, FIT_REQUIRED_SAMPLING)
        count, drawn_seed = sample_args(n_samples, seed)
        return [
            list(ranking)
            for ranking in mallows_sample(self.center, self.phi, count, drawn_seed)
        ]
