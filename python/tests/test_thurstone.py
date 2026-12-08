import math

import numpy as np
import pytest
from rankmodels import Thurstone

ABILITIES = {"a": 1.0, "b": 0.3, "c": 0.0}


def _normal_cdf(value):
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _comparisons():
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    return [pair for pair in pairs for _ in range(20)]


def _outcomes(count):
    return [0.0 if index % 5 == 0 else 1.0 for index in range(count)]


def _aggregated():
    comparisons, y, weights = [], [], []
    for first, second in [("a", "b"), ("a", "c"), ("b", "c")]:
        probability = _normal_cdf(ABILITIES[first] - ABILITIES[second])
        comparisons.append((first, second))
        y.append(probability)
        weights.append(10_000)
    return comparisons, y, weights


def test_fit_recovers_abilities():
    comparisons, y, weights = _aggregated()
    model = Thurstone().fit(comparisons, y, weights)

    assert model.converged
    assert model.abilities["a"] == pytest.approx(ABILITIES["a"], abs=1e-6)
    assert model.abilities["b"] == pytest.approx(ABILITIES["b"], abs=1e-6)
    assert model.abilities["c"] == 0.0
    assert list(model.coefficients) == ["player:a", "player:b"]
    assert math.isfinite(model.log_likelihood)
    assert model.log_likelihood == pytest.approx(
        float(model.log_prob(comparisons, y, weights).sum())
    )


def test_fit_recovers_ability_order():
    model = Thurstone().fit(_comparisons(), _outcomes(60))

    a = model.coefficients["player:a"]
    b = model.coefficients["player:b"]
    assert a > b > 0.0
    assert list(model.abilities)[-1] == "c"
    assert model.abilities["c"] == 0.0
    assert model.converged
    assert len(model.abilities) == 3
    assert len(model.coefficients) == 2


def test_predict_log_prob_and_score():
    comparisons, y, weights = _aggregated()
    model = Thurstone().fit(comparisons, y, weights)
    rows = [("a", "b"), ("c", "a")]
    outcomes = [1.0, 0.0]

    probability = model.predict(rows)
    assert probability.shape == (2,)
    assert probability[0] == pytest.approx(_normal_cdf(1.0 - 0.3), abs=1e-6)
    assert probability[1] < 0.5

    observed = np.asarray(outcomes)
    expected = np.where(observed == 1.0, np.log(probability), np.log1p(-probability))
    np.testing.assert_allclose(model.log_prob(rows, outcomes), expected)
    assert model.score(rows, outcomes) == pytest.approx(float(expected.mean()))


def test_abilities_and_standard_errors():
    comparisons, y, weights = _aggregated()
    model = Thurstone().fit(comparisons, y, weights)

    assert model.abilities["a"] == model.coefficients["player:a"]
    assert model.ability_se["a"] > 0.0
    assert model.ability_se["c"] == 0.0


def test_validation_errors():
    with pytest.raises(ValueError, match="at least one ranking or comparison"):
        Thurstone().fit([], [])

    with pytest.raises(TypeError):
        Thurstone().fit([("a", "b")])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="y must contain finite probabilities"):
        Thurstone().fit([("a", "b")], y=[1.5])
    with pytest.raises(ValueError, match="weights must be finite"):
        Thurstone().fit([("a", "b")], y=[1.0], weights=[-1.0])

    comparisons, y, weights = _aggregated()
    model = Thurstone().fit(comparisons, y, weights)
    with pytest.raises(ValueError, match="y must contain finite probabilities"):
        model.log_prob([("a", "b")], y=[1.5])
    with pytest.raises(ValueError, match="weights must be finite"):
        model.log_prob([("a", "b")], y=[1.0], weights=[-1.0])
    with pytest.raises(ValueError, match="unknown player"):
        model.predict([("a", "d")])

    with pytest.raises(ValueError, match="cannot be compared with itself"):
        Thurstone().fit([("1", 1)], [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be compared with itself"):
        model.predict([("1", 1)])  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="fit must be called"):
        Thurstone().predict([("a", "b")])
    with pytest.raises(RuntimeError, match="fit must be called"):
        Thurstone().log_prob([("a", "b")], y=[1.0])
    with pytest.raises(RuntimeError, match="fit must be called"):
        Thurstone().score([("a", "b")], y=[1.0])


def test_public_api_is_minimal():
    model = Thurstone()

    for name in ("coef", "loglik", "coefficient_table", "get_params"):
        assert not hasattr(model, name)
    assert not hasattr(model.abilities, "ability")
    assert not hasattr(model.abilities, "se")


def test_sampling_is_reproducible_and_returns_complete_rankings():
    model = Thurstone().fit(_comparisons(), _outcomes(60))

    rankings = model.sample(5, seed=42)
    assert rankings == model.sample(5, seed=42)
    assert len(rankings) == 5
    for ranking in rankings:
        assert sorted(ranking) == ["a", "b", "c"]


def test_sampling_rejects_invalid_arguments():
    model = Thurstone().fit(_comparisons(), _outcomes(60))

    with pytest.raises(RuntimeError, match="fit must be called"):
        Thurstone().sample()

    with pytest.raises(ValueError, match="n_samples must be"):
        model.sample(-1)

    with pytest.raises(TypeError, match="seed must be an integer"):
        model.sample(seed=1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="seed must be between"):
        model.sample(seed=2**64)


def test_sampling_favours_stronger_player():
    model = Thurstone().fit(_comparisons(), _outcomes(60))

    winners = [ranking[0] for ranking in model.sample(200, seed=7)]
    assert winners.count("a") > winners.count("c")


def test_custom_fit_options_still_work():
    model = Thurstone(tol=1e-8, max_iter=10).fit(_comparisons(), _outcomes(60))

    assert model.converged


def test_native_fit_class_is_exported():
    from rankmodels import rankmodels as native

    assert hasattr(native, "ThurstoneFit")
