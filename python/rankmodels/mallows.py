from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .rankmodels import mallows_fit, mallows_log_prob, mallows_sample
from .utils import is_integer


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
        rows = [list(row) for row in rankings]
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
        if not self._fitted:
            raise RuntimeError("fit must be called before evaluating rankings")

        rows = [list(row) for row in rankings]

        return np.asarray(mallows_log_prob(rows, self.center, self.phi), dtype=float)

    def score(self, rankings: Sequence[Sequence[str]]) -> float:
        """Return mean log probability, following estimator score conventions."""
        log_prob = self.log_prob(rankings)
        if log_prob.size == 0:
            raise ValueError("rankings must contain at least one ranking")

        return float(log_prob.mean())

    def sample(self, n_samples: int = 1, *, seed: int = 42) -> list[list[str]]:
        """Draw complete rankings from the fitted Mallows distribution."""
        if not self._fitted:
            raise RuntimeError("fit must be called before sampling rankings")
        if not is_integer(n_samples) or n_samples < 0:
            raise ValueError("n_samples must be a non-negative integer")
        if not is_integer(seed):
            raise TypeError("seed must be an integer")

        if not 0 <= seed < 2**64:
            raise ValueError("seed must be between 0 and 2**64 - 1")

        return [
            list(ranking)
            for ranking in mallows_sample(self.center, self.phi, int(n_samples), seed)
        ]
