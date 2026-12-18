import numpy as np
import pytest
from rankmodels import BabingtonSmith


def _rankings():
    return [
        ["a", "b", "c"],
        ["a", "b", "c"],
        ["a", "b", "c"],
        ["a", "c", "b"],
        ["b", "a", "c"],
        ["c", "a", "b"],
    ]


def _many_items(count):
    items = [f"p{i:02d}" for i in range(count)]
    return [items if index % 2 == 0 else list(reversed(items)) for index in range(10)]


def test_fit_recovers_pairwise_probabilities():
    model = BabingtonSmith().fit(_rankings())

    assert model.items == ["a", "b", "c"]
    assert set(model.probabilities) == {
        ("a", "b"),
        ("b", "a"),
        ("a", "c"),
        ("c", "a"),
        ("b", "c"),
        ("c", "b"),
    }
    assert ("a", "a") not in model.probabilities
    assert model.probabilities[("a", "b")] > 0.5
    assert model.probabilities[("a", "c")] > 0.5
    assert model.probabilities[("b", "c")] > 0.5
    assert model.probabilities[("b", "a")] == pytest.approx(
        1.0 - model.probabilities[("a", "b")]
    )
    assert model.probabilities[("c", "a")] == pytest.approx(
        1.0 - model.probabilities[("a", "c")]
    )
    assert model.probabilities[("c", "b")] == pytest.approx(
        1.0 - model.probabilities[("b", "c")]
    )
    assert model.n_rankings == 6
    assert np.isfinite(model.log_likelihood)


def test_log_prob_matches_pairwise_product_and_score():
    model = BabingtonSmith().fit(_rankings())
    rankings = _rankings()

    terms = model.log_prob(rankings)
    assert terms.shape == (6,)
    expected = (
        model.probabilities[("a", "b")]
        * model.probabilities[("a", "c")]
        * model.probabilities[("b", "c")]
    )
    assert terms[0] == pytest.approx(float(np.log(expected)))
    assert float(terms.sum()) == pytest.approx(model.log_likelihood, abs=1e-10)
    assert model.score(rankings) == pytest.approx(float(terms.mean()))


def test_predict_returns_pairwise_probabilities():
    model = BabingtonSmith().fit(_rankings())
    comparisons = [("a", "b"), ("b", "a"), ("a", "c")]

    probability = model.predict(comparisons)

    assert probability.shape == (3,)
    np.testing.assert_allclose(
        probability, [model.probabilities[pair] for pair in comparisons]
    )
    assert model.predict([("b", "a")])[0] == pytest.approx(
        1.0 - model.predict([("a", "b")])[0]
    )

    with pytest.raises(ValueError, match="unknown item"):
        model.predict([("a", "z")])
    with pytest.raises(ValueError, match="cannot be compared with itself"):
        model.predict([("a", "a")])
    with pytest.raises(ValueError, match="at least one ranking or comparison"):
        model.predict([])
    with pytest.raises(RuntimeError, match="fit must be called"):
        BabingtonSmith().predict(comparisons)


def test_validation_errors():
    with pytest.raises(ValueError, match="at least one ranking"):
        BabingtonSmith().fit([])

    model = BabingtonSmith().fit(_rankings())
    with pytest.raises(ValueError, match="unknown item"):
        model.log_prob([["a", "b"], ["a", "z"]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        BabingtonSmith().log_prob(_rankings())

    with pytest.raises(ValueError, match="n_samples"):
        model.sample(-1)
    with pytest.raises(TypeError, match="seed must be an integer"):
        model.sample(1, seed=1.5)  # type: ignore[arg-type]


def test_partial_rankings_are_supported():
    rankings = [["a"], ["a"], ["a"], ["b"], ["a", "c"], ["a", "c"]]
    model = BabingtonSmith().fit(rankings)

    assert model.items == ["a", "b", "c"]
    assert model.probabilities[("a", "b")] > 0.5
    assert model.probabilities[("a", "c")] > 0.5

    terms = model.log_prob(rankings)
    assert terms.shape == (len(rankings),)
    assert np.isfinite(terms).all()
    assert float(terms.sum()) == pytest.approx(model.log_likelihood, abs=1e-8)
    assert model.score([["a"]]) == pytest.approx(float(model.log_prob([["a"]])[0]))

    for ranking in model.sample(5, seed=42):
        assert sorted(ranking) == ["a", "b", "c"]


def test_native_log_prob_rejects_mismatched_probability_matrix():
    from rankmodels.rankmodels import babington_smith_log_prob

    with pytest.raises(ValueError, match="probability matrix must match items"):
        babington_smith_log_prob(
            [["a", "b", "c"]], ["a", "b", "c"], [[0.5, 0.7], [0.3, 0.5]]
        )


def test_exact_sampling_is_reproducible_and_complete():
    model = BabingtonSmith().fit(_rankings())

    first = model.sample(5, seed=42)
    assert model.sample(5, seed=42) == first
    for ranking in first:
        assert sorted(ranking) == ["a", "b", "c"]


def test_sampling_favours_stronger_pair():
    rankings = [["a", "b"]] * 20 + [["b", "a"]] * 2
    model = BabingtonSmith().fit(rankings)

    samples = model.sample(200, seed=7)
    first_count = sum(ranking[0] == "a" for ranking in samples)
    assert first_count > 150


def test_large_item_set_uses_mcmc_sampling():
    rankings = _many_items(25)
    model = BabingtonSmith().fit(rankings)

    samples = model.sample(3, seed=11)
    assert model.sample(3, seed=11) == samples
    for ranking in samples:
        assert sorted(ranking) == sorted(rankings[0])


def test_non_string_items_are_coerced():
    model = BabingtonSmith().fit([[1, 2], [1, 2], [2, 1]])  # type: ignore[arg-type]

    assert model.items == ["1", "2"]
    assert set(model.probabilities) == {("1", "2"), ("2", "1")}
    assert model.probabilities[("2", "1")] == pytest.approx(
        1.0 - model.probabilities[("1", "2")]
    )
    assert model.sample(2, seed=1)[0] in (["1", "2"], ["2", "1"])


def test_fit_weights_integer_expansion_matches_repeated_rows():
    expanded = [["A", "B", "C", "D"]] * 3 + [["D", "C", "B", "A"]]
    compact = [["A", "B", "C", "D"], ["D", "C", "B", "A"]]

    m_expanded = BabingtonSmith().fit(expanded)
    m_weighted = BabingtonSmith().fit(compact, weights=[3.0, 1.0])
    m_none = BabingtonSmith().fit(expanded, weights=None)

    assert m_weighted.items == m_expanded.items
    assert m_weighted.probabilities.keys() == m_expanded.probabilities.keys()
    for k in m_expanded.probabilities:
        assert m_weighted.probabilities[k] == pytest.approx(m_expanded.probabilities[k])
        assert m_none.probabilities[k] == pytest.approx(m_expanded.probabilities[k])
    assert m_weighted.log_likelihood == pytest.approx(m_expanded.log_likelihood)
    assert m_none.log_likelihood == pytest.approx(m_expanded.log_likelihood)
