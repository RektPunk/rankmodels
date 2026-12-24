from collections.abc import Sequence

from .constants import DEFAULT_MAX_ITER, DEFAULT_TOL, NEUTRAL_PROBABILITY
from .utils import float_vector, is_integer, pair_columns, pair_rows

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


class MallowsRankingModel(Model):
    center: list[str]
    distance: float

    def __init__(self) -> None:
        super().__init__()
        self.center = []
        self.distance = 0.0


class PairwiseMatrixModel(Model):
    items: list[str]
    probabilities: dict[tuple[str, str], float]
    _index: dict[str, int]
    _matrix_cache: list[list[float]]
    _matrix_signature: tuple[tuple[tuple[str, str], float], ...] | None

    def __init__(self) -> None:
        super().__init__()
        self.items = []
        self.probabilities = {}
        self._index = {}
        self._matrix_cache = []
        self._matrix_signature = None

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


class PairwiseComparisonModel(Model):
    coefficients: dict[str, float]
    abilities: dict[str, float]
    ability_se: dict[str, float]
    converged: bool
    _tol: float
    _max_iter: int
    _coefficients: list[float]
    _positions: dict[str, int]

    def __init__(
        self,
        *,
        tol: float = DEFAULT_TOL,
        max_iter: int = DEFAULT_MAX_ITER,
    ) -> None:
        super().__init__()
        self.coefficients = {}
        self.abilities = {}
        self.ability_se = {}
        self.converged = False
        self._tol = float(tol)
        self._max_iter = int(max_iter)
        self._coefficients = []
        self._positions = {}

    @staticmethod
    def float_outcomes(values: Sequence[float], length: int) -> list[float]:
        result = float_vector(values, "y", length)
        if any(not 0.0 <= value <= 1.0 for value in result):
            raise ValueError(Y_RANGE)
        return result

    def _pair_indices(
        self, comparisons: Sequence[Sequence[str]]
    ) -> tuple[list[int], list[int]]:
        self.check_fitted()
        rows = pair_rows(comparisons)
        unknown = {item for pair in rows for item in pair} - set(self.abilities)
        if unknown:
            raise ValueError(f"unknown item '{min(unknown)}'")
        return pair_columns(rows, self._positions)


class TiePairwiseComparisonModel(PairwiseComparisonModel):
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
