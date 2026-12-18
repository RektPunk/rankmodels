use crate::constants::{
    EPS, FINITE_COEFFICIENTS, MAX_ABILITY, MAX_ITER_ERROR, MIN_ITEMS, MIN_ITEMS_ERROR, PAIR_COLUMN,
    PAIR_LENGTH, RIDGE, TOL_ERROR,
};
use crate::linalg::solve;
use crate::numeric::{logistic, standard_errors};
use crate::ranking::{
    encode_partial_against, encode_partial_rankings, validate_unique, validate_weights,
};

const COEFFICIENT_LENGTH: &str = "coefficients must match items minus one baseline";

#[derive(Clone, Debug)]
pub struct PlackettLuceFit {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub std_errors: Vec<f64>,
    pub items: Vec<String>,
    pub log_likelihood: f64,
    pub converged: bool,
}

fn coefficient(beta: &[f64], index: usize) -> f64 {
    beta.get(index)
        .copied()
        .unwrap_or(0.0)
        .clamp(-MAX_ABILITY, MAX_ABILITY)
}

fn weight(beta: &[f64], index: usize) -> f64 {
    coefficient(beta, index).exp()
}

struct RankingTerms {
    last_index: usize,
    cumulative_inverse: Vec<f64>,
    cumulative_inverse_squared: Vec<f64>,
}

/// Precompute `D_r^-1` and its cumulative sums for one ranking.
///
/// `D_r` is the total weight of every item not ranked before position `r`, so
/// items missing from a partial ranking stay in the denominator throughout.
fn ranking_terms(ranking: &[usize], weights: &[f64]) -> RankingTerms {
    let total: f64 = weights.iter().sum();
    let mut removed = 0.0;
    let mut inverse_sum = 0.0;
    let mut inverse_square_sum = 0.0;
    let mut cumulative_inverse = Vec::with_capacity(ranking.len());
    let mut cumulative_inverse_squared = Vec::with_capacity(ranking.len());

    for &item in ranking {
        let inverse = (total - removed).max(EPS).recip();
        inverse_sum += inverse;
        inverse_square_sum += inverse * inverse;
        cumulative_inverse.push(inverse_sum);
        cumulative_inverse_squared.push(inverse_square_sum);
        removed += weights[item];
    }

    RankingTerms {
        last_index: ranking.len().saturating_sub(1),
        cumulative_inverse,
        cumulative_inverse_squared,
    }
}

fn information_and_gradient(
    encoded: &[Vec<usize>],
    sample_weights: &[f64],
    beta: &[f64],
    p: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut information = vec![vec![0.0; p]; p];
    let mut gradient = vec![0.0; p];
    let n_items = p + 1;
    let weights: Vec<f64> = (0..n_items).map(|item| weight(beta, item)).collect();
    let mut last_position = vec![0_usize; n_items];
    let mut ranked = vec![false; n_items];

    for (ranking, &sample_weight) in encoded.iter().zip(sample_weights) {
        let terms = ranking_terms(ranking, &weights);
        let total_inverse = terms.cumulative_inverse.last().copied().unwrap_or(0.0);
        let total_inverse_squared = terms
            .cumulative_inverse_squared
            .last()
            .copied()
            .unwrap_or(0.0);

        // Last position at which each item is still in the denominator.
        last_position.fill(terms.last_index);
        ranked.fill(false);
        for (position, &item) in ranking.iter().enumerate() {
            last_position[item] = position;
            ranked[item] = true;
        }

        for (position, &item) in ranking.iter().enumerate() {
            if item < p {
                let inverse = terms.cumulative_inverse[position];
                let inverse_squared = terms.cumulative_inverse_squared[position];
                gradient[item] += sample_weight * (1.0 - weights[item] * inverse);
                information[item][item] += sample_weight
                    * (weights[item] * inverse - weights[item] * weights[item] * inverse_squared);
            }
        }

        for item in 0..p {
            if !ranked[item] {
                gradient[item] -= sample_weight * weights[item] * total_inverse;
                information[item][item] += sample_weight
                    * (weights[item] * total_inverse
                        - weights[item] * weights[item] * total_inverse_squared);
            }
        }

        for first in 0..p {
            for second in (first + 1)..p {
                let position = last_position[first].min(last_position[second]);
                let cross = sample_weight
                    * weights[first]
                    * weights[second]
                    * terms.cumulative_inverse_squared[position];
                information[first][second] -= cross;
                information[second][first] -= cross;
            }
        }
    }

    (information, gradient)
}

fn log_likelihood(encoded: &[Vec<usize>], sample_weights: &[f64], beta: &[f64]) -> f64 {
    let weights: Vec<f64> = (0..=beta.len()).map(|item| weight(beta, item)).collect();
    let universe: f64 = weights.iter().sum();
    let mut total = 0.0;
    for (ranking, &sample_weight) in encoded.iter().zip(sample_weights) {
        let mut removed = 0.0;
        let mut value = 0.0;
        for &item in ranking {
            let denominator = (universe - removed).max(EPS);
            value += coefficient(beta, item) - denominator.ln();
            removed += weights[item];
        }
        total += sample_weight * value;
    }
    total
}

pub fn fit(
    rankings: &[Vec<String>],
    sample_weights: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<PlackettLuceFit, String> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(TOL_ERROR.to_string());
    }
    if max_iter == 0 {
        return Err(MAX_ITER_ERROR.to_string());
    }
    let (items, encoded) = encode_partial_rankings(rankings)?;
    validate_weights(sample_weights, encoded.len())?;
    let p = items.len() - 1;
    let mut beta = vec![0.0; p];
    let mut converged = false;

    for _ in 0..max_iter {
        let (information, gradient) = information_and_gradient(&encoded, sample_weights, &beta, p);
        let step = solve(information, &gradient, RIDGE)?;
        let next: Vec<f64> = step
            .iter()
            .enumerate()
            .map(|(index, &change)| {
                (coefficient(&beta, index) + change).clamp(-MAX_ABILITY, MAX_ABILITY)
            })
            .collect();
        let delta = next
            .iter()
            .zip(&beta)
            .map(|(&new, &old)| (new - old).abs())
            .fold(0.0_f64, f64::max);

        beta = next;
        if delta < tol {
            converged = true;
            break;
        }
    }

    let (final_information, _) = information_and_gradient(&encoded, sample_weights, &beta, p);
    let std_errors = standard_errors(&final_information, RIDGE);

    Ok(PlackettLuceFit {
        coefficients: beta.clone(),
        coef_names: items.iter().take(p).cloned().collect(),
        std_errors,
        items,
        log_likelihood: log_likelihood(&encoded, sample_weights, &beta),
        converged,
    })
}

fn validate_coefficients(coefficients: &[f64]) -> Result<(), String> {
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(FINITE_COEFFICIENTS.to_string());
    }
    Ok(())
}

fn validate_fitted(coefficients: &[f64], items: &[String]) -> Result<(), String> {
    if items.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    if coefficients.len() + 1 != items.len() {
        return Err(COEFFICIENT_LENGTH.to_string());
    }
    validate_coefficients(coefficients)?;
    validate_unique(items)
}

pub fn log_prob(
    rankings: &[Vec<String>],
    coefficients: &[f64],
    items: &[String],
) -> Result<Vec<f64>, String> {
    validate_fitted(coefficients, items)?;
    let encoded = encode_partial_against(rankings, items)?;
    let weights: Vec<f64> = (0..items.len())
        .map(|item| weight(coefficients, item))
        .collect();
    let universe: f64 = weights.iter().sum();
    Ok(encoded
        .iter()
        .map(|ranking| {
            let mut total = 0.0;
            let mut removed = 0.0;
            for &item in ranking {
                let denominator = (universe - removed).max(EPS);
                total += coefficient(coefficients, item) - denominator.ln();
                removed += weights[item];
            }
            total
        })
        .collect())
}

pub fn pairwise_probability(
    coefficients: &[f64],
    left: &[usize],
    right: &[usize],
) -> Result<Vec<f64>, String> {
    validate_coefficients(coefficients)?;
    if left.len() != right.len() {
        return Err(PAIR_LENGTH.to_string());
    }
    if left
        .iter()
        .chain(right)
        .any(|&index| index > coefficients.len())
    {
        return Err(PAIR_COLUMN.to_string());
    }
    Ok(left
        .iter()
        .zip(right)
        .map(|(&first, &second)| {
            let difference = coefficient(coefficients, first) - coefficient(coefficients, second);
            logistic(difference).clamp(EPS, 1.0 - EPS)
        })
        .collect())
}
