import numpy as np
import pytest
from rankmodels import Benter
from rankmodels.rankmodels import (
    benter_log_prob,
    benter_sample,
    plackett_luce_log_prob,
)


def _rankings():
    return [
        ["a", "b", "c"],
        ["a", "b", "c"],
        ["a", "b", "c"],
        ["a", "c", "b"],
        ["a", "c", "b"],
        ["b", "a", "c"],
        ["b", "c", "a"],
        ["c", "a", "b"],
    ]


def test_fit_recovers_ability_order_and_damping():
    model = Benter().fit(_rankings())

    a = model.coefficients["a"]
    b = model.coefficients["b"]
    assert a > b > 0.0
    assert model.abilities["a"] > model.abilities["b"] > model.abilities["c"]
    assert model.abilities["a"] == a
    assert model.abilities["b"] == b
    assert model.abilities["c"] == 0.0
    assert model.ability_se["a"] > 0.0
    assert model.ability_se["c"] == 0.0

    assert len(model.damping) == 2
    assert model.damping[0] == 1.0
    assert 0.0 < model.damping[1] <= 1.0
    assert model.damping_se[0] == 0.0
    assert model.damping_se[1] > 0.0
    assert model.converged
    assert np.isfinite(model.log_likelihood)
    assert model.items == ["a", "b", "c"]


def test_log_prob_matches_log_likelihood_and_score():
    model = Benter().fit(_rankings())
    rankings = _rankings()

    terms = model.log_prob(rankings)
    assert terms.shape == (len(rankings),)
    assert np.isfinite(terms).all()
    assert float(terms.sum()) == pytest.approx(model.log_likelihood, abs=1e-8)
    assert model.score(rankings) == pytest.approx(float(terms.mean()))


def test_predict_pairwise_probability():
    model = Benter().fit(_rankings())

    probability = model.predict([("a", "b"), ("c", "a")])
    assert probability.shape == (2,)
    assert probability[0] > 0.5
    assert probability[1] < 0.5
    assert probability[0] + model.predict([("b", "a")])[0] == pytest.approx(1.0)


def test_validation_errors():
    with pytest.raises(ValueError, match="at least one ranking"):
        Benter().fit([])

    with pytest.raises(ValueError, match="at least one item"):
        Benter().fit([["a", "b"], []])

    with pytest.raises(ValueError, match="duplicate items"):
        Benter().fit([["a", "a", "b"]])

    with pytest.raises(ValueError, match="tol"):
        Benter(tol=0.0).fit(_rankings())

    with pytest.raises(ValueError, match="max_iter"):
        Benter(max_iter=0).fit(_rankings())

    model = Benter().fit(_rankings())
    with pytest.raises(ValueError, match="unknown item"):
        model.log_prob([["a", "b"], ["a", "z"]])
    with pytest.raises(ValueError, match="unknown item"):
        model.predict([("a", "z")])
    with pytest.raises(RuntimeError, match="fit must be called"):
        Benter().predict([("a", "b")])
    with pytest.raises(RuntimeError, match="fit must be called"):
        Benter().log_prob([["a", "b"]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        Benter().sample()

    with pytest.raises(ValueError, match="n_samples"):
        model.sample(-1)
    with pytest.raises(TypeError, match="seed must be an integer"):
        model.sample(1, seed=1.5)  # type: ignore[arg-type]


def test_partial_rankings_are_supported():
    rankings = [["a"], ["a"], ["a"], ["b"], ["a", "c"], ["a", "c"]]
    model = Benter().fit(rankings)

    assert model.items == ["a", "b", "c"]
    assert model.abilities["a"] > model.abilities["b"]
    assert model.abilities["a"] > model.abilities["c"]

    terms = model.log_prob(rankings)
    assert terms.shape == (len(rankings),)
    assert np.isfinite(terms).all()
    assert float(terms.sum()) == pytest.approx(model.log_likelihood, abs=1e-8)
    assert model.score([["a"]]) == pytest.approx(float(model.log_prob([["a"]])[0]))

    for ranking in model.sample(5, seed=42):
        assert sorted(ranking) == ["a", "b", "c"]


def test_sampling_is_reproducible_and_complete():
    model = Benter().fit(_rankings())

    first = model.sample(20, seed=42)
    assert model.sample(20, seed=42) == first
    for ranking in first:
        assert sorted(ranking) == ["a", "b", "c"]


def test_sampling_favours_stronger_item():
    model = Benter().fit([["a", "b"]] * 20 + [["b", "a"]] * 2)

    samples = model.sample(300, seed=7)
    first_count = sum(ranking[0] == "a" for ranking in samples)
    assert first_count > 250


def test_all_ones_damping_matches_plackett_luce():
    items = ["a", "b", "c"]
    coefficients = [1.0, -0.5]

    benter = benter_log_prob(_rankings(), items, coefficients, [1.0, 1.0])
    plackett_luce = plackett_luce_log_prob(_rankings(), items, coefficients)
    np.testing.assert_allclose(benter, plackett_luce, atol=1e-12)


def test_fit_recovers_damping_from_sampled_data():
    items = ["a", "b", "c", "d"]
    coefficients = [1.2, 0.4, -0.5]
    damping = [1.0, 0.5, 0.3]
    rankings = benter_sample(items, coefficients, damping, 6000, 27)

    model = Benter().fit(rankings)

    assert model.damping[0] == 1.0
    assert model.damping[1] == pytest.approx(0.5, abs=0.15)
    assert model.damping[2] == pytest.approx(0.3, abs=0.15)


def test_non_string_items_are_coerced():
    model = Benter().fit([[1, 2], [1, 2], [2, 1]])  # type: ignore[arg-type]

    assert model.items == ["1", "2"]
    assert set(model.coefficients) <= {"1"}
    assert model.predict([(1, 2)]).shape == (1,)  # type: ignore[arg-type]


def test_fit_weights_integer_expansion_matches_repeated_rows():
    expanded = [["A", "B", "C", "D"]] * 3 + [["D", "C", "B", "A"]]
    compact = [["A", "B", "C", "D"], ["D", "C", "B", "A"]]

    m_expanded = Benter().fit(expanded)
    m_weighted = Benter().fit(compact, weights=[3.0, 1.0])
    m_none = Benter().fit(expanded, weights=None)

    assert m_weighted.items == m_expanded.items
    names = list(m_expanded.coefficients.keys())
    assert np.allclose(
        [m_weighted.coefficients[n] for n in names],
        [m_expanded.coefficients[n] for n in names],
    )
    assert np.allclose(m_weighted.damping, m_expanded.damping)
    assert np.allclose(
        [m_none.coefficients[n] for n in names],
        [m_expanded.coefficients[n] for n in names],
    )
    assert m_weighted.log_likelihood == pytest.approx(m_expanded.log_likelihood)
    assert m_none.log_likelihood == pytest.approx(m_expanded.log_likelihood)
