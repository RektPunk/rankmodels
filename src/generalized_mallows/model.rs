use crate::constants::{BISECTION_STEPS, MIN_ITEMS, PHI_RANGE, min_items_error};
use crate::mallows::model::fit as fit_mallows;
use crate::ranking::{encode_against, encode_rankings, index_items};

#[derive(Debug, PartialEq)]
pub struct GeneralizedMallowsFit {
    pub center: Vec<String>,
    /// Stage-specific inversion parameters, from the first insertion stage onward.
    pub phi: Vec<f64>,
    pub log_likelihood: f64,
}

pub fn fit(rankings: &[Vec<String>]) -> Result<GeneralizedMallowsFit, String> {
    let (items, encoded) = encode_rankings(rankings, "Generalized Mallows")?;
    let initial = fit_mallows(rankings)?;
    let center: Vec<String> = initial.center;
    let codes = encode_against(rankings, &center)?;
    let n = items.len();
    let mut counts = vec![0.0; n.saturating_sub(1)];
    for ranking in &codes {
        let mut position = vec![0; n];
        for (rank, &item) in ranking.iter().enumerate() {
            position[item] = rank;
        }
        for stage in 0..n.saturating_sub(1) {
            counts[stage] += (stage + 1..n)
                .filter(|&later| position[later] < position[stage])
                .count() as f64;
        }
    }
    let phi: Vec<f64> = counts
        .iter()
        .enumerate()
        .map(|(stage, &count)| estimate_phi(count / encoded.len() as f64, n - stage - 1))
        .collect();
    let log_likelihood = encoded
        .iter()
        .map(|ranking| log_prob_encoded(ranking, &phi))
        .sum();
    Ok(GeneralizedMallowsFit {
        center,
        phi,
        log_likelihood,
    })
}

pub fn log_prob(
    rankings: &[Vec<String>],
    center: &[String],
    phi: &[f64],
) -> Result<Vec<f64>, String> {
    validate(center, phi)?;
    let encoded = encode_against(rankings, center)?;
    Ok(encoded.iter().map(|r| log_prob_encoded(r, phi)).collect())
}

pub(crate) fn validate(center: &[String], phi: &[f64]) -> Result<(), String> {
    if center.len() < MIN_ITEMS {
        return Err(min_items_error("Generalized Mallows"));
    }
    if phi.len() != center.len() - 1 {
        return Err("phi must have one value for each non-final insertion stage".into());
    }
    if phi
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(PHI_RANGE.to_string());
    }
    index_items(center)?;
    Ok(())
}

fn component_log_partition(phi: f64, max_inversions: usize) -> f64 {
    if phi == 0.0 {
        return 0.0;
    }
    let max_log = max_inversions as f64 * phi.ln();
    max_log
        + (0..=max_inversions)
            .map(|k| (k as f64 * phi.ln() - max_log).exp())
            .sum::<f64>()
            .ln()
}

pub(crate) fn log_prob_encoded(ranking: &[usize], phi: &[f64]) -> f64 {
    let n = ranking.len();
    let mut position = vec![0; n];
    for (rank, &item) in ranking.iter().enumerate() {
        position[item] = rank;
    }
    let mut log_p = 0.0;
    for stage in 0..n.saturating_sub(1) {
        let inversions = (stage + 1..n)
            .filter(|&later| position[later] < position[stage])
            .count();
        let parameter = phi[stage];
        if parameter == 0.0 {
            if inversions != 0 {
                return f64::NEG_INFINITY;
            }
        } else {
            log_p += inversions as f64 * parameter.ln()
                - component_log_partition(parameter, n - stage - 1);
        }
    }
    log_p
}

fn expected_inversions(phi: f64, max: usize) -> f64 {
    let weights: Vec<f64> = (0..=max).map(|k| phi.powi(k as i32)).collect();
    weights
        .iter()
        .enumerate()
        .map(|(k, w)| k as f64 * w)
        .sum::<f64>()
        / weights.iter().sum::<f64>()
}

fn estimate_phi(mean: f64, max: usize) -> f64 {
    if mean <= 0.0 {
        return 0.0;
    }
    if mean >= max as f64 / 2.0 {
        return 1.0;
    }
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..BISECTION_STEPS {
        let middle = (low + high) / 2.0;
        if expected_inversions(middle, max) < mean {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low + high) / 2.0
}
