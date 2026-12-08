from collections.abc import Sequence

from .constants import DEFAULT_MAX_ITER, DEFAULT_TOL
from .utils import float_vector, is_integer

Y_RANGE = "y must contain finite probabilities in [0, 1]"
OUTCOME_RANGE = "outcome must contain -1, 0, or 1"
FIT_REQUIRED = "fit must be called before using the model"


class Model:
    log_likelihood: float
    n_items: int
    n_rankings: int
    _fitted: bool

    def __init__(self) -> None:
        self.log_likelihood = float("nan")
        self.n_items = 0
        self.n_rankings = 0
        self._fitted = False

    def check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(FIT_REQUIRED)


class ComparisonModel(Model):
    coefficients: dict[str, float]
    abilities: dict[str, float]
    ability_se: dict[str, float]
    converged: bool
    _tol: float
    _max_iter: int
    _coefficients: list[float]
    _positions: dict[str, int]

    def __init__(
        self, *, tol: float = DEFAULT_TOL, max_iter: int = DEFAULT_MAX_ITER
    ) -> None:
        super().__init__()
        self._tol = float(tol)
        self._max_iter = int(max_iter)
        self.coefficients = {}
        self.abilities = {}
        self.ability_se = {}
        self.converged = False
        self._coefficients = []
        self._positions = {}

    @staticmethod
    def float_outcomes(values: Sequence[float], length: int) -> list[float]:
        result = float_vector(values, "y", length)
        if any(not 0.0 <= value <= 1.0 for value in result):
            raise ValueError(Y_RANGE)
        return result


class TieComparisonModel(ComparisonModel):
    tie_parameter: float
    tie_parameter_se: float

    def __init__(
        self,
        *,
        tol: float = DEFAULT_TOL,
        max_iter: int = DEFAULT_MAX_ITER,
    ) -> None:
        super().__init__(tol=tol, max_iter=max_iter)
        self.tie_parameter = float("nan")
        self.tie_parameter_se = float("nan")

    @staticmethod
    def int_outcomes(values: Sequence[int], length: int) -> list[int]:
        result = list(values)
        if len(result) != length:
            raise ValueError(f"outcome must have {length} entries")
        if any(
            not is_integer(value) or int(value) not in (-1, 0, 1) for value in result
        ):
            raise ValueError(OUTCOME_RANGE)
        return [int(value) for value in result]
