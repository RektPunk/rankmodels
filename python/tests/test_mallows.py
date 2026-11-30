import math

import numpy as np
import pytest
from rankmodels import Mallows


def test_perfect_agreement_fits_zero_dispersion():
    rankings = [["a", "b", "c"], ["a", "b", "c"]]
    model = Mallows()
    model.fit(rankings)

    assert model.center == ["a", "b", "c"]
    assert model.phi == 0.0
    assert model.distance == 0
    assert model.log_likelihood == 0.0
    np.testing.assert_array_equal(model.log_prob(rankings), [0.0, 0.0])
    assert np.isneginf(model.log_prob([["c", "b", "a"]])[0])


def test_uniform_sample_fits_uniform_distribution():
    rankings = [
        ["a", "b", "c"],
        ["a", "c", "b"],
        ["b", "a", "c"],
        ["b", "c", "a"],
        ["c", "a", "b"],
        ["c", "b", "a"],
    ]
    model = Mallows()
    model.fit(rankings)

    assert model.phi == 1.0
    assert model.distance == 9
    assert model.log_likelihood == pytest.approx(-6 * math.log(6))
    np.testing.assert_allclose(model.log_prob(rankings), -math.log(6))
    assert model.score(rankings) == pytest.approx(-math.log(6))


def test_fit_finds_central_ranking_and_interior_dispersion():
    rankings = [
        ["a", "b", "c"],
        ["a", "b", "c"],
        ["b", "a", "c"],
    ]
    model = Mallows()
    model.fit(rankings)

    assert model.center == ["a", "b", "c"]
    assert 0.0 < model.phi < 1.0
    assert model.distance == 1
    assert math.isfinite(model.log_likelihood)


@pytest.mark.parametrize(
    "rankings",
    [
        [],
        [[]],
        [["a", "a"]],
        [["a", "b"], ["a", "c"]],
        [["a", "b"], ["a"]],
    ],
)
def test_fit_rejects_invalid_rankings(rankings):
    with pytest.raises(ValueError):
        Mallows().fit(rankings)


def test_log_prob_requires_a_fitted_model():
    with pytest.raises(RuntimeError, match="fit must be called"):
        Mallows().log_prob([["a", "b"]])


def test_fit_recovers_small_consensus():
    rankings = [["a", "b", "c"], ["a", "b", "c"], ["b", "a", "c"]]
    model = Mallows().fit(rankings)

    assert model.center == ["a", "b", "c"]
    assert model.distance == 1


def test_fit_supports_more_than_exact_item_limit():
    ranking = [f"item-{i:02d}" for i in range(21)]
    model = Mallows().fit([ranking] * 3)

    assert model.center == ranking
    assert model.distance == 0
    assert model.n_items == 21
    np.testing.assert_array_equal(model.log_prob([ranking]), [0.0])
