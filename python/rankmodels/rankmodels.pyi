from collections.abc import Sequence

class BenterFit:
    @property
    def coefficients(self) -> list[float]: ...
    @property
    def coef_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> list[float]: ...
    @property
    def damping(self) -> list[float]: ...
    @property
    def damping_se(self) -> list[float]: ...
    @property
    def items(self) -> list[str]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def converged(self) -> bool: ...

class BradleyTerryFit:
    @property
    def coefficients(self) -> list[float]: ...
    @property
    def coef_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> list[float]: ...
    @property
    def levels(self) -> list[str]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def converged(self) -> bool: ...

class DavidsonFit:
    @property
    def coefficients(self) -> list[float]: ...
    @property
    def coef_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> list[float]: ...
    @property
    def tie_parameter(self) -> float: ...
    @property
    def tie_parameter_se(self) -> float: ...
    @property
    def levels(self) -> list[str]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def converged(self) -> bool: ...

class RaoKupperFit:
    @property
    def coefficients(self) -> list[float]: ...
    @property
    def coef_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> list[float]: ...
    @property
    def tie_parameter(self) -> float: ...
    @property
    def tie_parameter_se(self) -> float: ...
    @property
    def levels(self) -> list[str]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def converged(self) -> bool: ...

class ThurstoneFit:
    @property
    def coefficients(self) -> list[float]: ...
    @property
    def coef_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> list[float]: ...
    @property
    def levels(self) -> list[str]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def converged(self) -> bool: ...

class MallowsFit:
    @property
    def center(self) -> list[str]: ...
    @property
    def phi(self) -> float: ...
    @property
    def distance(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...

class MallowsCayleyFit:
    @property
    def center(self) -> list[str]: ...
    @property
    def phi(self) -> float: ...
    @property
    def distance(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...

class MallowsHammingFit:
    @property
    def center(self) -> list[str]: ...
    @property
    def phi(self) -> float: ...
    @property
    def distance(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...

class GeneralizedMallowsFit:
    @property
    def center(self) -> list[str]: ...
    @property
    def phi(self) -> list[float]: ...
    @property
    def log_likelihood(self) -> float: ...

class PlackettLuceFit:
    @property
    def coefficients(self) -> list[float]: ...
    @property
    def coef_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> list[float]: ...
    @property
    def items(self) -> list[str]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def converged(self) -> bool: ...

class BabingtonSmithFit:
    @property
    def items(self) -> list[str]: ...
    @property
    def probabilities(self) -> list[list[float]]: ...
    @property
    def n_rankings(self) -> int: ...
    @property
    def log_likelihood(self) -> float: ...

class MallowsBradleyTerryFit:
    @property
    def items(self) -> list[str]: ...
    @property
    def abilities(self) -> list[float]: ...
    @property
    def probabilities(self) -> list[list[float]]: ...
    @property
    def n_rankings(self) -> int: ...
    @property
    def log_likelihood(self) -> float: ...

def bradley_terry_fit(
    left: Sequence[int],
    right: Sequence[int],
    y: Sequence[float],
    weights: Sequence[float],
    levels: Sequence[str],
    tol: float = 1e-10,
    max_iter: int = 100,
) -> BradleyTerryFit: ...
def bradley_terry_predict(
    coefficients: Sequence[float], left: Sequence[int], right: Sequence[int]
) -> list[float]: ...
def bradley_terry_log_prob(
    coefficients: Sequence[float],
    left: Sequence[int],
    right: Sequence[int],
    y: Sequence[float],
    weights: Sequence[float],
) -> list[float]: ...
def bradley_terry_sample(
    abilities: Sequence[float],
    levels: Sequence[str],
    n_samples: int = 1,
    seed: int = 42,
) -> list[list[str]]: ...
def davidson_fit(
    left: Sequence[int],
    right: Sequence[int],
    outcome: Sequence[int],
    weights: Sequence[float],
    levels: Sequence[str],
    tol: float = 1e-10,
    max_iter: int = 100,
) -> DavidsonFit: ...
def davidson_predict(
    coefficients: Sequence[float],
    tie_parameter: float,
    left: Sequence[int],
    right: Sequence[int],
) -> tuple[list[float], list[float], list[float]]: ...
def davidson_log_prob(
    coefficients: Sequence[float],
    tie_parameter: float,
    left: Sequence[int],
    right: Sequence[int],
    outcome: Sequence[int],
    weights: Sequence[float],
) -> list[float]: ...
def rao_kupper_fit(
    left: Sequence[int],
    right: Sequence[int],
    outcome: Sequence[int],
    weights: Sequence[float],
    levels: Sequence[str],
    tol: float = 1e-10,
    max_iter: int = 100,
) -> RaoKupperFit: ...
def rao_kupper_predict(
    coefficients: Sequence[float],
    tie_parameter: float,
    left: Sequence[int],
    right: Sequence[int],
) -> tuple[list[float], list[float], list[float]]: ...
def rao_kupper_log_prob(
    coefficients: Sequence[float],
    tie_parameter: float,
    left: Sequence[int],
    right: Sequence[int],
    outcome: Sequence[int],
    weights: Sequence[float],
) -> list[float]: ...
def thurstone_fit(
    left: Sequence[int],
    right: Sequence[int],
    y: Sequence[float],
    weights: Sequence[float],
    levels: Sequence[str],
    tol: float = 1e-10,
    max_iter: int = 100,
) -> ThurstoneFit: ...
def thurstone_predict(
    coefficients: Sequence[float], left: Sequence[int], right: Sequence[int]
) -> list[float]: ...
def thurstone_log_prob(
    coefficients: Sequence[float],
    left: Sequence[int],
    right: Sequence[int],
    y: Sequence[float],
    weights: Sequence[float],
) -> list[float]: ...
def thurstone_sample(
    abilities: Sequence[float],
    levels: Sequence[str],
    n_samples: int = 1,
    seed: int = 42,
) -> list[list[str]]: ...
def mallows_fit(
    rankings: Sequence[Sequence[str]], weights: Sequence[float]
) -> MallowsFit: ...
def mallows_log_prob(
    rankings: Sequence[Sequence[str]], center: Sequence[str], phi: float
) -> list[float]: ...
def mallows_sample(
    center: Sequence[str], phi: float, n_samples: int, seed: int
) -> list[list[str]]: ...
def mallows_cayley_fit(
    rankings: Sequence[Sequence[str]], weights: Sequence[float]
) -> MallowsCayleyFit: ...
def mallows_cayley_log_prob(
    rankings: Sequence[Sequence[str]], center: Sequence[str], phi: float
) -> list[float]: ...
def mallows_cayley_sample(
    center: Sequence[str], phi: float, n_samples: int, seed: int
) -> list[list[str]]: ...
def mallows_hamming_fit(
    rankings: Sequence[Sequence[str]], weights: Sequence[float]
) -> MallowsHammingFit: ...
def mallows_hamming_log_prob(
    rankings: Sequence[Sequence[str]], center: Sequence[str], phi: float
) -> list[float]: ...
def mallows_hamming_sample(
    center: Sequence[str], phi: float, n_samples: int, seed: int
) -> list[list[str]]: ...
def benter_fit(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float],
    tol: float = 1e-10,
    max_iter: int = 100,
) -> BenterFit: ...
def benter_log_prob(
    rankings: Sequence[Sequence[str]],
    coefficients: Sequence[float],
    items: Sequence[str],
    damping: Sequence[float],
) -> list[float]: ...
def benter_predict(
    coefficients: Sequence[float], left: Sequence[int], right: Sequence[int]
) -> list[float]: ...
def benter_sample(
    coefficients: Sequence[float],
    items: Sequence[str],
    damping: Sequence[float],
    n_samples: int = 1,
    seed: int = 42,
) -> list[list[str]]: ...
def generalized_mallows_fit(
    rankings: Sequence[Sequence[str]], weights: Sequence[float]
) -> GeneralizedMallowsFit: ...
def generalized_mallows_log_prob(
    rankings: Sequence[Sequence[str]], center: Sequence[str], phi: Sequence[float]
) -> list[float]: ...
def generalized_mallows_sample(
    center: Sequence[str], phi: Sequence[float], n_samples: int = 1, seed: int = 42
) -> list[list[str]]: ...
def plackett_luce_fit(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float],
    tol: float = 1e-10,
    max_iter: int = 100,
) -> PlackettLuceFit: ...
def plackett_luce_log_prob(
    rankings: Sequence[Sequence[str]],
    coefficients: Sequence[float],
    items: Sequence[str],
) -> list[float]: ...
def plackett_luce_predict(
    coefficients: Sequence[float], left: Sequence[int], right: Sequence[int]
) -> list[float]: ...
def plackett_luce_sample(
    coefficients: Sequence[float],
    items: Sequence[str],
    n_samples: int = 1,
    seed: int = 42,
) -> list[list[str]]: ...
def babington_smith_fit(
    rankings: Sequence[Sequence[str]], weights: Sequence[float]
) -> BabingtonSmithFit: ...
def babington_smith_log_prob(
    rankings: Sequence[Sequence[str]],
    items: Sequence[str],
    probabilities: Sequence[Sequence[float]],
) -> list[float]: ...
def babington_smith_sample(
    items: Sequence[str],
    probabilities: Sequence[Sequence[float]],
    n_samples: int = 1,
    seed: int = 42,
) -> list[list[str]]: ...
def mallows_bradley_terry_fit(
    rankings: Sequence[Sequence[str]], weights: Sequence[float]
) -> MallowsBradleyTerryFit: ...
def mallows_bradley_terry_log_prob(
    rankings: Sequence[Sequence[str]],
    items: Sequence[str],
    probabilities: Sequence[Sequence[float]],
) -> list[float]: ...
def mallows_bradley_terry_sample(
    items: Sequence[str],
    probabilities: Sequence[Sequence[float]],
    n_samples: int = 1,
    seed: int = 42,
) -> list[list[str]]: ...
