use crate::constants::{
    FINITE_COEFFICIENTS, MAX_ABILITY, MAX_ITER_ERROR, MIN_ITEMS, MIN_ITEMS_ERROR, RIDGE, TOL_ERROR,
};
use crate::linalg::solve;
use crate::numeric::{logistic, standard_errors};
use crate::ranking::{
    encode_partial_against, encode_partial_rankings, validate_unique, validate_weights,
};

const COEFFICIENT_LENGTH: &str = "coefficients must match items minus one baseline";
const DAMPING_LENGTH: &str = "damping must match items minus one baseline";
const DAMPING_RANGE: &str = "damping must contain finite values in (0, 1]";
const DAMPING_FIRST: &str = "first damping must be 1 for identifiability";
const MIN_DAMPING: f64 = 1e-3;

#[derive(Clone, Debug)]
pub struct BenterFit {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub std_errors: Vec<f64>,
    pub damping: Vec<f64>,
    pub damping_se: Vec<f64>,
    pub items: Vec<String>,
    pub log_likelihood: f64,
    pub converged: bool,
}

pub(crate) fn coefficient(beta: &[f64], index: usize) -> f64 {
    beta.get(index)
        .copied()
        .unwrap_or(0.0)
        .clamp(-MAX_ABILITY, MAX_ABILITY)
}

fn damping_at(damping: &[f64], stage: usize) -> f64 {
    damping.get(stage).copied().unwrap_or(1.0)
}

/// Softmax probabilities over the items still available at one stage.
///
/// Writes probabilities into `out` and returns `log(sum_j exp(alpha * beta_j))` over available
/// items. The max-shift keeps the exponentials finite.
fn stage_probabilities_into(beta: &[f64], alpha: f64, available: &[bool], out: &mut [f64]) -> f64 {
    let mut maximum = f64::NEG_INFINITY;
    for (item, &is_available) in available.iter().enumerate() {
        if is_available {
            let score = alpha * beta[item];
            if score > maximum {
                maximum = score;
            }
        }
    }

    let mut total = 0.0;
    for (item, slot) in out.iter_mut().enumerate() {
        if available[item] {
            let weight = (alpha * beta[item] - maximum).exp();
            *slot = weight;
            total += weight;
        } else {
            *slot = 0.0;
        }
    }

    let inverse = total.recip();
    for slot in out.iter_mut() {
        *slot *= inverse;
    }

    maximum + total.ln()
}

struct Accumulation {
    beta_gradient: Vec<f64>,
    beta_information: Vec<Vec<f64>>,
    damping_gradient: Vec<f64>,
    damping_information: Vec<f64>,
}

/// One pass over all rankings accumulating gradients and observed information.
fn clamped_beta(beta: &[f64], n_items: usize) -> Vec<f64> {
    let mut out = vec![0.0; n_items];
    for (item, slot) in out.iter_mut().enumerate().take(beta.len()) {
        *slot = beta[item].clamp(-MAX_ABILITY, MAX_ABILITY);
    }
    out
}

fn accumulate(
    encoded: &[Vec<usize>],
    sample_weights: &[f64],
    beta: &[f64],
    damping: &[f64],
    p: usize,
) -> Accumulation {
    let n_items = p + 1;
    let beta = clamped_beta(beta, n_items);
    let mut beta_gradient = vec![0.0; p];
    let mut beta_information = vec![vec![0.0; p]; p];
    let mut damping_gradient = vec![0.0; n_items.saturating_sub(1)];
    let mut damping_information = vec![0.0; n_items.saturating_sub(1)];
    let mut available = vec![false; n_items];
    let mut probabilities = vec![0.0; n_items];

    for (ranking, &sample_weight) in encoded.iter().zip(sample_weights) {
        available.fill(true);
        for (stage, &winner) in ranking.iter().enumerate() {
            if stage > 0 {
                available[ranking[stage - 1]] = false;
            }
            let alpha = damping_at(damping, stage);
            stage_probabilities_into(&beta, alpha, &available, &mut probabilities);

            for (item, &probability) in probabilities.iter().take(p).enumerate() {
                let target = if winner == item { 1.0 } else { 0.0 };
                beta_gradient[item] += sample_weight * alpha * (target - probability);
            }

            for first in 0..p {
                let first_probability = probabilities[first];
                let diagonal = alpha * alpha * first_probability * (1.0 - first_probability);
                beta_information[first][first] += sample_weight * diagonal;
                for (second, &second_probability) in
                    probabilities.iter().enumerate().take(p).skip(first + 1)
                {
                    let cross = alpha * alpha * first_probability * second_probability;
                    beta_information[first][second] -= sample_weight * cross;
                    beta_information[second][first] -= sample_weight * cross;
                }
            }

            if stage >= 1 && stage < n_items - 1 {
                let mut mean = 0.0;
                for (item, &probability) in probabilities.iter().enumerate() {
                    mean += probability * beta[item];
                }
                damping_gradient[stage] += sample_weight * (beta[winner] - mean);
                for (item, &probability) in probabilities.iter().enumerate() {
                    let difference = beta[item] - mean;
                    damping_information[stage] +=
                        sample_weight * probability * difference * difference;
                }
            }
        }
    }

    Accumulation {
        beta_gradient,
        beta_information,
        damping_gradient,
        damping_information,
    }
}

fn log_likelihood_encoded(
    encoded: &[Vec<usize>],
    sample_weights: &[f64],
    beta: &[f64],
    damping: &[f64],
) -> f64 {
    let n_items = beta.len() + 1;
    let beta = clamped_beta(beta, n_items);
    let mut available = vec![false; n_items];
    let mut probabilities = vec![0.0; n_items];
    let mut total = 0.0;

    for (ranking, &sample_weight) in encoded.iter().zip(sample_weights) {
        available.fill(true);
        let mut value = 0.0;
        for (stage, &winner) in ranking.iter().enumerate() {
            if stage > 0 {
                available[ranking[stage - 1]] = false;
            }
            let alpha = damping_at(damping, stage);
            let log_denominator =
                stage_probabilities_into(&beta, alpha, &available, &mut probabilities);
            value += alpha * beta[winner] - log_denominator;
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
) -> Result<BenterFit, String> {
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
    let mut damping = vec![1.0; p];
    let mut converged = false;
    let mut last = Accumulation {
        beta_gradient: vec![0.0; p],
        beta_information: vec![vec![0.0; p]; p],
        damping_gradient: vec![0.0; p],
        damping_information: vec![0.0; p],
    };

    for _ in 0..max_iter {
        let current = accumulate(&encoded, sample_weights, &beta, &damping, p);
        let step = solve(
            current.beta_information.clone(),
            &current.beta_gradient,
            RIDGE,
        )?;
        let mut delta = 0.0_f64;

        for (item, &change) in step.iter().enumerate() {
            let next = (coefficient(&beta, item) + change).clamp(-MAX_ABILITY, MAX_ABILITY);
            delta = delta.max((next - beta[item]).abs());
            beta[item] = next;
        }
        for (stage, damping_value) in damping.iter_mut().enumerate().skip(1) {
            let step =
                current.damping_gradient[stage] / (current.damping_information[stage] + RIDGE);
            let next = (*damping_value + step).clamp(MIN_DAMPING, 1.0);
            delta = delta.max((next - *damping_value).abs());
            *damping_value = next;
        }

        last = current;
        if delta < tol {
            converged = true;
            break;
        }
    }

    if !converged {
        // Refresh information at the final parameters for standard errors.
        last = accumulate(&encoded, sample_weights, &beta, &damping, p);
    }

    let std_errors = standard_errors(&last.beta_information, RIDGE);
    let mut damping_se = vec![0.0; p];
    for (stage, &value) in last.damping_information.iter().enumerate() {
        if stage >= 1 {
            damping_se[stage] = 1.0 / (value + RIDGE).sqrt();
        }
    }

    let log_likelihood = log_likelihood_encoded(&encoded, sample_weights, &beta, &damping);

    Ok(BenterFit {
        coefficients: beta.clone(),
        coef_names: items.iter().take(p).cloned().collect(),
        std_errors,
        damping,
        damping_se,
        items,
        log_likelihood,
        converged,
    })
}

fn validate_coefficients(coefficients: &[f64]) -> Result<(), String> {
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(FINITE_COEFFICIENTS.to_string());
    }
    Ok(())
}

fn validate_damping(damping: &[f64]) -> Result<(), String> {
    if damping
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0 || *value > 1.0)
    {
        return Err(DAMPING_RANGE.to_string());
    }
    if damping.first().copied() != Some(1.0) {
        return Err(DAMPING_FIRST.to_string());
    }
    Ok(())
}

pub(crate) fn validate_fitted(
    coefficients: &[f64],
    items: &[String],
    damping: &[f64],
) -> Result<(), String> {
    if items.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    if coefficients.len() + 1 != items.len() {
        return Err(COEFFICIENT_LENGTH.to_string());
    }
    if damping.len() + 1 != items.len() {
        return Err(DAMPING_LENGTH.to_string());
    }
    validate_coefficients(coefficients)?;
    validate_damping(damping)?;
    validate_unique(items)
}

pub fn log_prob(
    rankings: &[Vec<String>],
    items: &[String],
    coefficients: &[f64],
    damping: &[f64],
) -> Result<Vec<f64>, String> {
    validate_fitted(coefficients, items, damping)?;
    let encoded = encode_partial_against(rankings, items)?;
    let n_items = items.len();
    let beta = clamped_beta(coefficients, n_items);
    let mut available = vec![false; n_items];
    let mut probabilities = vec![0.0; n_items];
    let mut result = Vec::with_capacity(encoded.len());

    for ranking in encoded {
        available.fill(true);
        let mut total = 0.0;
        for (stage, &winner) in ranking.iter().enumerate() {
            if stage > 0 {
                available[ranking[stage - 1]] = false;
            }
            let alpha = damping_at(damping, stage);
            let log_denominator =
                stage_probabilities_into(&beta, alpha, &available, &mut probabilities);
            total += alpha * beta[winner] - log_denominator;
        }
        result.push(total);
    }

    Ok(result)
}

pub fn pairwise_probability(
    left: &[usize],
    right: &[usize],
    coefficients: &[f64],
) -> Result<Vec<f64>, String> {
    validate_coefficients(coefficients)?;
    if left.len() != right.len() {
        return Err("left and right must have the same length".to_string());
    }
    let n_items = coefficients.len() + 1;
    if left.iter().chain(right).any(|&item| item >= n_items) {
        return Err("comparison contains an unknown item".to_string());
    }
    Ok(left
        .iter()
        .zip(right)
        .map(|(&first, &second)| {
            logistic(coefficient(coefficients, first) - coefficient(coefficients, second))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::coefficient;
    use super::stage_probabilities_into;

    #[test]
    fn stage_probabilities_are_normalized() {
        let beta = vec![0.5, -0.2];
        let available = vec![true, true, false];
        let mut probabilities = vec![0.0; 3];
        let log_denominator = stage_probabilities_into(&beta, 0.5, &available, &mut probabilities);
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(probabilities[2], 0.0);
        assert!(log_denominator.is_finite());
    }

    #[test]
    fn coefficient_defaults_to_the_baseline() {
        assert_eq!(coefficient(&[1.0], 1), 0.0);
    }
}
