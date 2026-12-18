import math
from collections import Counter
from fractions import Fraction
from itertools import permutations
from typing import cast

import numpy as np
import pytest
from rankmodels import GeneralizedMallows, Mallows
from rankmodels.rankmodels import (
    generalized_mallows_log_prob,
    generalized_mallows_sample,
)


def weighted_rankings(center: list[str], phi: list[float]) -> list[list[str]]:
    all_rankings = [list(ranking) for ranking in permutations(center)]
    probabilities = np.exp(generalized_mallows_log_prob(all_rankings, center, phi))
    scale = math.lcm(
        *(
            Fraction(float(probability)).limit_denominator().denominator
            for probability in probabilities
        )
    )
    return [
        ranking
        for ranking, probability in zip(all_rankings, probabilities, strict=True)
        for _ in range(round(probability * scale))
    ]


def test_perfect_agreement_fits_zero_dispersion():
    rankings = [["a", "b", "c"], ["a", "b", "c"]]
    model = GeneralizedMallows().fit(rankings)

    assert model.center == ["a", "b", "c"]
    assert model.phi == [0.0, 0.0]
    assert model.log_likelihood == 0.0
    np.testing.assert_array_equal(model.log_prob(rankings), [0.0, 0.0])
    assert np.isneginf(model.log_prob([["c", "b", "a"]])[0])


def test_uniform_data_fits_uniform_stage_parameters():
    rankings = [list(ranking) for ranking in permutations(["a", "b", "c"])]
    model = GeneralizedMallows().fit(rankings)

    assert model.phi == [1.0, 1.0]
    assert model.log_likelihood == pytest.approx(-6 * math.log(6))
    np.testing.assert_allclose(model.log_prob(rankings), -math.log(6))
    assert model.score(rankings) == pytest.approx(-math.log(6))


def test_fit_recovers_central_ranking_and_stage_parameters():
    center = ["a", "b", "c"]
    rankings = weighted_rankings(center, [0.5, 0.25])
    model = GeneralizedMallows().fit(rankings)

    assert model.center == center
    np.testing.assert_allclose(model.phi, [0.5, 0.25], atol=1e-12)
    assert model.log_likelihood == pytest.approx(float(model.log_prob(rankings).sum()))


def test_fit_log_likelihood_uses_center_relative_order():
    rankings = [["c", "a", "b"], ["c", "a", "b"]]
    model = GeneralizedMallows().fit(rankings)

    assert model.center == ["c", "a", "b"]
    assert model.log_likelihood == 0.0
    assert model.log_likelihood == pytest.approx(float(model.log_prob(rankings).sum()))


def test_fit_log_likelihood_matches_log_prob_for_non_sorted_center():
    rankings = [["c", "a", "b"], ["c", "b", "a"], ["a", "c", "b"]]
    model = GeneralizedMallows().fit(rankings)

    assert model.log_likelihood == pytest.approx(float(model.log_prob(rankings).sum()))


def test_fit_refines_center_for_stage_weighted_data():
    center = ["item006", "item000", "item004", "item002"]
    phi = [0.853, 0.712, 0.619]
    rankings = generalized_mallows_sample(center, phi, 2000, seed=1603)
    model = GeneralizedMallows().fit(rankings)

    assert model.center == center
    assert model.log_likelihood == pytest.approx(float(model.log_prob(rankings).sum()))


def test_fit_is_not_worse_than_the_mallows_center():
    center = ["c", "a", "b"]
    rankings = generalized_mallows_sample(center, [0.85, 0.15], 2000, seed=603)
    model = GeneralizedMallows().fit(rankings)
    mallows_center = Mallows().fit(rankings).center
    mallows_log_likelihood = float(
        np.sum(generalized_mallows_log_prob(rankings, mallows_center, model.phi))
    )

    assert model.center == center
    assert model.log_likelihood >= mallows_log_likelihood - 1e-9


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
        GeneralizedMallows().fit(rankings)


def test_log_prob_and_sample_require_a_fitted_model():
    model = GeneralizedMallows()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.log_prob([["a", "b"]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.sample()


def test_fit_supports_more_than_exact_center_limit():
    ranking = [f"item-{i:02d}" for i in range(21)]
    model = GeneralizedMallows().fit([ranking] * 3)

    assert model.center == ranking
    assert model.phi == [0.0] * 20
    assert model.n_items == 21
    np.testing.assert_array_equal(model.log_prob([ranking]), [0.0])


def test_sample_is_reproducible_and_returns_complete_rankings():
    model = GeneralizedMallows().fit(
        [["a", "b", "c"], ["a", "b", "c"], ["b", "a", "c"]]
    )

    first = model.sample(20, seed=42)
    assert first == model.sample(20, seed=42)
    assert len(first) == 20
    assert all(sorted(ranking) == ["a", "b", "c"] for ranking in first)


def test_zero_phi_sampling_returns_the_center():
    center = ["c", "a", "b"]
    model = GeneralizedMallows().fit([center, center])

    assert model.sample(10, seed=7) == [center] * 10


def test_sample_distribution_matches_stagewise_log_probabilities():
    center = ["a", "b", "c"]
    rankings = weighted_rankings(center, [0.5, 0.25])
    model = GeneralizedMallows().fit(rankings)
    all_rankings = [list(ranking) for ranking in permutations(center)]
    probabilities = np.exp(model.log_prob(all_rankings))

    draws = model.sample(30_000, seed=11)
    observed = Counter(map(tuple, draws))

    assert sum(observed.values()) == 30_000
    for ranking, probability in zip(all_rankings, probabilities, strict=True):
        assert abs(observed[tuple(ranking)] / 30_000 - probability) < 0.015


def test_sample_rejects_invalid_arguments():
    model = GeneralizedMallows().fit([["a", "b"], ["a", "b"]])

    with pytest.raises(ValueError, match="n_samples"):
        model.sample(-1)
    with pytest.raises(TypeError, match="seed"):
        model.sample(1, seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        model.sample(1, seed=-1)


def test_sample_rejects_boolean_arguments():
    model = GeneralizedMallows().fit([["a", "b"], ["a", "b"]])

    with pytest.raises(ValueError, match="n_samples"):
        model.sample(cast(int, True))
    with pytest.raises(TypeError, match="seed"):
        model.sample(1, seed=cast(int, False))


def test_log_prob_is_finite_for_tight_dispersion_and_many_items():
    n_items = 200
    center = [f"item-{i:03d}" for i in range(n_items)]
    phi = [1e-3] * (n_items - 1)

    values = generalized_mallows_log_prob([center], center, phi)

    assert math.isfinite(values[0])


def test_fit_is_finite_for_near_perfect_data_with_many_items():
    n_items = 120
    center = [f"item-{i:03d}" for i in range(n_items)]
    swapped = center.copy()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    rankings = [center] * 999 + [swapped]

    model = GeneralizedMallows().fit(rankings)
    log_probs = model.log_prob(rankings)

    assert math.isfinite(model.log_likelihood)
    assert np.all(np.isfinite(log_probs))
    assert model.log_likelihood == pytest.approx(float(log_probs.sum()))


def test_log_prob_rejects_empty_rankings():
    model = GeneralizedMallows().fit([["a", "b"], ["a", "b"]])

    with pytest.raises(ValueError, match="at least one ranking"):
        model.log_prob([])


def test_non_string_items_are_coerced():
    model = GeneralizedMallows().fit([[1, 2], [1, 2]])  # type: ignore[arg-type]

    assert model.center == ["1", "2"]
    assert model.log_prob([[1, 2]]).shape == (1,)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "phi",
    [[], [0.2, 0.4], [-0.1], [1.1], [float("nan")], [float("inf")]],
)
def test_log_prob_rejects_invalid_stage_parameters(phi):
    with pytest.raises(ValueError, match="phi"):
        generalized_mallows_log_prob([["a", "b"]], ["a", "b"], phi)


def test_fit_weights_integer_expansion_matches_repeated_rows():
    expanded = [["A", "B", "C", "D"]] * 3 + [["D", "C", "B", "A"]]
    compact = [["A", "B", "C", "D"], ["D", "C", "B", "A"]]

    m_expanded = GeneralizedMallows().fit(expanded)
    m_weighted = GeneralizedMallows().fit(compact, weights=[3.0, 1.0])
    m_none = GeneralizedMallows().fit(expanded, weights=None)

    assert m_weighted.center == m_expanded.center
    assert np.allclose(m_weighted.phi, m_expanded.phi)
    assert m_weighted.log_likelihood == pytest.approx(m_expanded.log_likelihood)
    assert m_none.center == m_expanded.center
    assert np.allclose(m_none.phi, m_expanded.phi)
    assert m_none.log_likelihood == pytest.approx(m_expanded.log_likelihood)
