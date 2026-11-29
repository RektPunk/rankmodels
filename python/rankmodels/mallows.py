from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .rankmodels import mallows_fit, mallows_log_prob


class Mallows:
    center: list[str]
    phi: float
    distance: int
    log_likelihood: float
    n_items: int
    n_rankings: int

    def __init__(self) -> None:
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
