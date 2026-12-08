import math

import numpy as np
import pytest
from rankmodels import BradleyTerry


def _comparisons():
    pairs = [("a", "b"), ("b", "c"), ("a", "c")]
    return [pair for pair in pairs for _ in range(20)]


def _outcomes(count):
    return [0.0 if index % 5 == 0 else 1.0 for index in range(count)]


def test_fit_recovers_ability_order():
    model = BradleyTerry().fit(_comparisons(), _outcomes(60))

    a = model.coefficients["player:a"]
    b = model.coefficients["player:b"]
    assert a > b > 0.0
    assert list(model.abilities)[-1] == "c"
    assert model.abilities["c"] == 0.0
    assert model.converged
    assert math.isfinite(model.log_likelihood)
    assert model.log_likelihood == pytest.approx(
        float(model.log_prob(_comparisons(), _outcomes(60)).sum())
    )
    assert len(model.abilities) == 3
    assert len(model.coefficients) == 2


def test_predict_log_prob_and_score():
    model = BradleyTerry().fit(_comparisons(), _outcomes(60))
    comparisons = [("a", "b"), ("c", "a")]

    probability = model.predict(comparisons)
    assert probability.shape == (2,)
    assert probability[0] > 0.5
    assert probability[1] < 0.5

    outcomes = [1.0, 0.0]
    observed = np.asarray(outcomes)
    expected = np.where(observed == 1.0, np.log(probability), np.log1p(-probability))
    np.testing.assert_allclose(model.log_prob(comparisons, outcomes), expected)
    assert model.score(comparisons, outcomes) == pytest.approx(float(expected.mean()))


def test_abilities_and_standard_errors():
    model = BradleyTerry().fit(_comparisons(), _outcomes(60))

    assert model.abilities["a"] == model.coefficients["player:a"]
    assert model.ability_se["a"] > 0.0
    assert model.ability_se["c"] == 0.0


def test_validation_errors():
    with pytest.raises(ValueError, match="at least one ranking or comparison"):
        BradleyTerry().fit([], [])

    with pytest.raises(TypeError):
        BradleyTerry().fit([("a", "b")])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="y must contain finite probabilities"):
        BradleyTerry().fit([("a", "b")], y=[1.5])

    model = BradleyTerry().fit(_comparisons(), _outcomes(60))
    with pytest.raises(ValueError, match="y must contain finite probabilities"):
        model.log_prob([("a", "b")], y=[1.5])
    with pytest.raises(ValueError, match="weights must be finite"):
        model.log_prob([("a", "b")], y=[1.0], weights=[-1.0])
    with pytest.raises(ValueError, match="unknown player"):
        model.predict([("a", "d")])

    with pytest.raises(ValueError, match="cannot be compared with itself"):
        BradleyTerry().fit([("1", 1)], [1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be compared with itself"):
        model.predict([("1", 1)])  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="fit must be called"):
        BradleyTerry().predict([("a", "b")])


def test_public_api_is_minimal():
    model = BradleyTerry()

    for name in ("coef", "loglik", "coefficient_table", "get_params"):
        assert not hasattr(model, name)
    assert not hasattr(model.abilities, "ability")
    assert not hasattr(model.abilities, "se")


def test_custom_fit_options_still_work():
    model = BradleyTerry(tol=1e-8, max_iter=10).fit(_comparisons(), _outcomes(60))

    assert model.converged


def test_sampling_is_reproducible_and_returns_complete_rankings():
    model = BradleyTerry().fit(_comparisons(), _outcomes(60))

    rankings = model.sample(5, seed=42)
    assert rankings == model.sample(5, seed=42)
    assert len(rankings) == 5
    for ranking in rankings:
        assert sorted(ranking) == ["a", "b", "c"]


def test_sampling_rejects_invalid_arguments():
    model = BradleyTerry().fit(_comparisons(), _outcomes(60))

    with pytest.raises(RuntimeError, match="fit must be called"):
        BradleyTerry().sample()

    with pytest.raises(ValueError, match="n_samples must be"):
        model.sample(-1)

    with pytest.raises(TypeError, match="seed must be an integer"):
        model.sample(seed=1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="seed must be between"):
        model.sample(seed=2**64)


def test_sampling_favours_stronger_player():
    model = BradleyTerry().fit(_comparisons(), _outcomes(60))

    winners = [ranking[0] for ranking in model.sample(200, seed=7)]
    assert winners.count("a") > winners.count("c")


def test_native_fit_classes_are_exported():
    from rankmodels import rankmodels as native

    for name in (
        "BradleyTerryFit",
        "MallowsFit",
        "PlackettLuceFit",
        "BabingtonSmithFit",
    ):
        assert hasattr(native, name)
