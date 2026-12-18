import math
from collections import Counter
from itertools import permutations
from typing import cast

import numpy as np
import pytest
from rankmodels import MallowsHamming
from rankmodels.rankmodels import mallows_hamming_log_prob, mallows_hamming_sample


def hamming_distance(ranking: list[str], center: list[str]) -> int:
    return sum(item != expected for item, expected in zip(ranking, center, strict=True))


def test_perfect_agreement_fits_zero_dispersion():
    rankings = [["a", "b", "c"], ["a", "b", "c"]]
    model = MallowsHamming()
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
    model = MallowsHamming()
    model.fit(rankings)

    assert model.phi == 1.0
    assert model.distance == 12
    assert model.log_likelihood == pytest.approx(-6 * math.log(6))
    np.testing.assert_allclose(model.log_prob(rankings), -math.log(6))
    assert model.score(rankings) == pytest.approx(-math.log(6))


def test_fit_finds_central_ranking_and_interior_dispersion():
    rankings = [
        ["a", "b", "c"],
        ["a", "b", "c"],
        ["b", "a", "c"],
    ]
    model = MallowsHamming()
    model.fit(rankings)

    assert model.center == ["a", "b", "c"]
    assert 0.0 < model.phi < 1.0
    assert model.distance == 2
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
        MallowsHamming().fit(rankings)


def test_log_prob_requires_a_fitted_model():
    with pytest.raises(RuntimeError, match="fit must be called"):
        MallowsHamming().log_prob([["a", "b"]])


def test_fit_recovers_small_consensus():
    rankings = [["a", "b", "c"], ["a", "b", "c"], ["b", "a", "c"]]
    model = MallowsHamming().fit(rankings)

    assert model.center == ["a", "b", "c"]
    assert model.distance == 2


def test_fit_supports_more_than_exact_item_limit():
    ranking = [f"item-{i:02d}" for i in range(21)]
    model = MallowsHamming().fit([ranking] * 3)

    assert model.center == ranking
    assert model.distance == 0
    assert model.n_items == 21
    np.testing.assert_array_equal(model.log_prob([ranking]), [0.0])


def test_sample_is_reproducible_and_returns_complete_rankings():
    model = MallowsHamming().fit([["a", "b", "c"], ["a", "b", "c"], ["b", "a", "c"]])

    first = model.sample(20, seed=42)
    second = model.sample(20, seed=42)

    assert first == second
    assert len(first) == 20
    for ranking in first:
        assert sorted(ranking) == ["a", "b", "c"]


def test_zero_phi_sampling_returns_the_center():
    model = MallowsHamming().fit([["c", "a", "b"], ["c", "a", "b"]])

    draws = model.sample(10, seed=7)

    assert draws == [["c", "a", "b"]] * 10


def test_sample_distribution_matches_the_fitted_likelihood():
    center = ["a", "b", "c"]
    perms = list(permutations(center))

    draws = mallows_hamming_sample(center, 0.5, 60_000, 11)
    observed = Counter(map(tuple, draws))
    expected = np.exp(
        np.asarray(
            mallows_hamming_log_prob([list(perm) for perm in perms], center, 0.5)
        )
    )

    assert sum(observed.values()) == 60_000
    for perm, probability in zip(perms, expected, strict=True):
        assert abs(observed[perm] / 60_000 - probability) < 0.01


def test_fit_recovers_exact_hamming_frequencies():
    center = ["a", "b", "c"]
    counts = [8, 0, 2, 1]
    rankings = []
    for perm in permutations(center):
        distance = hamming_distance(list(perm), center)
        rankings.extend([list(perm)] * counts[distance])

    model = MallowsHamming().fit(rankings)

    assert model.center == center
    assert model.phi == pytest.approx(0.5)


def test_fit_recovers_sampled_center_and_dispersion():
    center = [f"i{i:02d}" for i in range(8)]
    rankings = mallows_hamming_sample(center, 0.5, 4000, 27)
    model = MallowsHamming().fit(rankings)

    assert model.center == center
    assert model.phi == pytest.approx(0.5, abs=0.05)


def test_sample_rejects_invalid_arguments():
    model = MallowsHamming().fit([["a", "b"], ["a", "b"]])

    with pytest.raises(RuntimeError, match="fit must be called"):
        MallowsHamming().sample()
    with pytest.raises(ValueError, match="n_samples"):
        model.sample(-1)
    with pytest.raises(TypeError, match="seed"):
        model.sample(1, seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        model.sample(1, seed=-1)


def test_log_prob_rejects_empty_rankings():
    model = MallowsHamming().fit([["a", "b"], ["a", "b"]])

    with pytest.raises(ValueError, match="at least one ranking"):
        model.log_prob([])


def test_non_string_items_are_coerced():
    model = MallowsHamming().fit([[1, 2], [1, 2]])  # type: ignore[arg-type]

    assert model.center == ["1", "2"]
    assert model.log_prob([[1, 2]]).shape == (1,)  # type: ignore[arg-type]


def test_sample_rejects_boolean_arguments():
    model = MallowsHamming().fit([["a", "b"], ["a", "b"]])

    with pytest.raises(ValueError, match="n_samples"):
        model.sample(cast(int, True))
    with pytest.raises(TypeError, match="seed"):
        model.sample(1, seed=cast(int, False))


def test_fit_weights_integer_expansion_matches_repeated_rows():
    expanded = [["A", "B", "C", "D"]] * 3 + [["D", "C", "B", "A"]]
    compact = [["A", "B", "C", "D"], ["D", "C", "B", "A"]]

    m_expanded = MallowsHamming().fit(expanded)
    m_weighted = MallowsHamming().fit(compact, weights=[3.0, 1.0])
    m_none = MallowsHamming().fit(expanded, weights=None)

    assert m_weighted.center == m_expanded.center
    assert m_weighted.phi == pytest.approx(m_expanded.phi)
    assert m_weighted.distance == pytest.approx(m_expanded.distance)
    assert m_weighted.log_likelihood == pytest.approx(m_expanded.log_likelihood)
    assert m_none.center == m_expanded.center
    assert m_none.phi == pytest.approx(m_expanded.phi)
    assert m_none.distance == pytest.approx(m_expanded.distance)
    assert m_none.log_likelihood == pytest.approx(m_expanded.log_likelihood)
