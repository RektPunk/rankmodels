import math

import numpy as np
import pytest
from rankmodels import Davidson

ABILITIES = {"a": 1.0, "b": 0.3, "c": 0.0}
TIE_PARAMETER = 0.8


def _probabilities(first, second, tie_parameter):
    first_weight = math.exp(first)
    second_weight = math.exp(second)
    tie_weight = tie_parameter * math.exp(0.5 * (first + second))
    total = first_weight + tie_weight + second_weight
    return first_weight / total, tie_weight / total, second_weight / total


def _aggregated(count=10_000):
    comparisons, outcome, weights = [], [], []
    for first, second in [("a", "b"), ("a", "c"), ("b", "c")]:
        categories = _probabilities(ABILITIES[first], ABILITIES[second], TIE_PARAMETER)
        for category, probability in zip((1, 0, -1), categories, strict=True):
            comparisons.append((first, second))
            outcome.append(category)
            weights.append(round(count * probability))
    return comparisons, outcome, weights


def _no_ties():
    comparisons, outcome = [], []
    for category, count in ((1, 30), (-1, 10)):
        comparisons.extend([("a", "b")] * count)
        outcome.extend([category] * count)
    for category, count in ((1, 20), (-1, 15)):
        comparisons.extend([("b", "c")] * count)
        outcome.extend([category] * count)
    return comparisons, outcome


def test_fit_recovers_abilities_and_tie_parameter():
    comparisons, outcome, weights = _aggregated()
    model = Davidson().fit(comparisons, outcome, weights)

    assert model.converged
    assert model.abilities["a"] == pytest.approx(ABILITIES["a"], abs=1e-3)
    assert model.abilities["b"] == pytest.approx(ABILITIES["b"], abs=1e-3)
    assert model.abilities["c"] == 0.0
    assert model.tie_parameter == pytest.approx(TIE_PARAMETER, abs=1e-3)
    assert model.tie_parameter_se > 0.0
    assert math.isfinite(model.log_likelihood)
    assert model.log_likelihood == pytest.approx(
        float(model.log_prob(comparisons, outcome, weights).sum())
    )
    assert list(model.coefficients) == ["player:a", "player:b"]


def test_predict_log_prob_and_score():
    comparisons, outcome, weights = _aggregated()
    model = Davidson().fit(comparisons, outcome, weights)
    rows = [("a", "b"), ("c", "a")]
    outcomes = [1, -1]
    row_weights = [2, 3]

    probability = model.predict(rows)
    assert probability.shape == (2, 3)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
    assert probability[0, 0] > probability[0, 2]
    assert probability[1, 2] > probability[1, 0]

    expected = np.array(
        [
            row_weights[0] * np.log(probability[0, 0]),
            row_weights[1] * np.log(probability[1, 2]),
        ]
    )
    np.testing.assert_allclose(model.log_prob(rows, outcomes, row_weights), expected)
    assert model.score(rows, outcomes, row_weights) == pytest.approx(
        float(expected.mean())
    )


def test_no_ties_reduces_to_bradley_terry():
    comparisons, outcome = _no_ties()
    model = Davidson().fit(comparisons, outcome)

    assert model.converged
    assert model.tie_parameter < 1e-6
    assert model.abilities["a"] == pytest.approx(math.log(4.0), abs=1e-6)
    assert model.abilities["b"] == pytest.approx(math.log(20 / 15), abs=1e-6)


def test_abilities_and_standard_errors():
    comparisons, outcome, weights = _aggregated()
    model = Davidson().fit(comparisons, outcome, weights)

    assert model.abilities["a"] == model.coefficients["player:a"]
    assert model.ability_se["a"] > 0.0
    assert model.ability_se["c"] == 0.0
    for value in [*model.abilities.values(), *model.ability_se.values()]:
        assert math.isfinite(value)
    assert math.isfinite(model.tie_parameter_se)


def test_validation_errors():
    with pytest.raises(ValueError, match="at least one ranking or comparison"):
        Davidson().fit([], [])

    with pytest.raises(TypeError):
        Davidson().fit([("a", "b")])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="outcome must contain -1, 0, or 1"):
        Davidson().fit([("a", "b")], outcome=[2])
    with pytest.raises(ValueError, match="outcome must have 1 entries"):
        Davidson().fit([("a", "b")], outcome=[1, 0])
    with pytest.raises(ValueError, match="weights must be finite"):
        Davidson().fit([("a", "b")], outcome=[1], weights=[-1.0])
    with pytest.raises(ValueError, match="weights must have 1 entries"):
        Davidson().fit([("a", "b")], outcome=[1], weights=[1.0, 2.0])

    comparisons, outcome, weights = _aggregated()
    model = Davidson().fit(comparisons, outcome, weights)
    with pytest.raises(ValueError, match="outcome must contain -1, 0, or 1"):
        model.log_prob([("a", "b")], outcome=[2])
    with pytest.raises(ValueError, match="weights must be finite"):
        model.log_prob([("a", "b")], outcome=[1], weights=[-1.0])
    with pytest.raises(ValueError, match="unknown player"):
        model.predict([("a", "d")])

    with pytest.raises(ValueError, match="cannot be compared with itself"):
        Davidson().fit([("1", 1)], outcome=[1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be compared with itself"):
        model.predict([("1", 1)])  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="fit must be called"):
        Davidson().predict([("a", "b")])
    with pytest.raises(RuntimeError, match="fit must be called"):
        Davidson().log_prob([("a", "b")], outcome=[1])
    with pytest.raises(RuntimeError, match="fit must be called"):
        Davidson().score([("a", "b")], outcome=[1])


def test_public_api_is_minimal():
    model = Davidson()

    for name in ("coef", "loglik", "coefficient_table", "get_params", "sample"):
        assert not hasattr(model, name)
    assert not hasattr(model.abilities, "ability")
    assert not hasattr(model.abilities, "se")


def test_custom_fit_options_still_work():
    comparisons, outcome, weights = _aggregated()
    model = Davidson(tol=1e-8, max_iter=10).fit(comparisons, outcome, weights)

    assert model.converged


def test_native_fit_class_is_exported():
    from rankmodels import rankmodels as native

    assert hasattr(native, "DavidsonFit")
