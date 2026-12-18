use std::collections::HashMap;

use crate::constants::{BISECTION_STEPS, MIN_ITEMS, MIN_ITEMS_ERROR, PHI_RANGE};
use crate::mallows::model::fit as fit_mallows;
use crate::ranking::{
    encode_against, encode_rankings, index_items, pairwise_wins, validate_weights,
};

const MAX_REFINEMENT_ROUNDS: usize = 64;
const SEARCH_BISECTION_STEPS: usize = 24;
const MIN_PAIRWISE_IMBALANCE: f64 = 0.3;

#[derive(Debug, PartialEq)]
pub struct GeneralizedMallowsFit {
    pub center: Vec<String>,
    /// Stage-specific inversion parameters, from the first insertion stage onward.
    pub phi: Vec<f64>,
    pub log_likelihood: f64,
}

pub fn fit(rankings: &[Vec<String>], weights: &[f64]) -> Result<GeneralizedMallowsFit, String> {
    let (items, encoded) = encode_rankings(rankings)?;
    validate_weights(weights, encoded.len())?;
    let wins = pairwise_wins(&encoded, items.len(), weights);
    let initial = fit_mallows(rankings, weights)?;
    let index = index_items(&items)?;
    let initial_center: Vec<usize> = initial
        .center
        .iter()
        .map(|item| index[item.as_str()])
        .collect();
    let total_weight: f64 = weights.iter().sum();
    let (center_indices, phi) = refine_center(&wins, total_weight, &initial_center);
    let center = center_indices
        .iter()
        .map(|&position| items[position].clone())
        .collect();
    let counts = counts_from_wins(&wins, &center_indices);
    let log_likelihood = log_likelihood_from_counts(&counts, &phi, total_weight);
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
        return Err(MIN_ITEMS_ERROR.to_string());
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
    if phi <= 0.0 {
        return 0.0;
    }
    if phi >= 1.0 {
        return ((max_inversions + 1) as f64).ln();
    }
    let remaining = -(((max_inversions + 1) as f64) * phi.ln()).exp_m1();
    remaining.ln() - (-phi).ln_1p()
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
    if phi <= 0.0 || max == 0 {
        return 0.0;
    }
    if phi >= 1.0 {
        return max as f64 / 2.0;
    }
    let rate = -phi.ln();
    let complement = -(-rate).exp_m1();
    let log_term = -(max as f64) * rate + (max as f64 * complement).ln_1p();
    let numerator = phi * log_term.exp_m1();
    let denominator = complement * (-((max + 1) as f64) * rate).exp_m1();
    numerator / denominator
}

fn estimate_phi(mean: f64, max: usize) -> f64 {
    estimate_phi_with_steps(mean, max, BISECTION_STEPS)
}

fn estimate_phi_with_steps(mean: f64, max: usize, steps: usize) -> f64 {
    if mean <= 0.0 {
        return 0.0;
    }
    if mean >= max as f64 / 2.0 {
        return 1.0;
    }
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..steps {
        let middle = (low + high) / 2.0;
        if expected_inversions(middle, max) < mean {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low + high) / 2.0
}

/// Skip the expensive refinement when no item pair is strongly preferred.
///
/// Uniform data has near-balanced pairwise wins, where the Kemeny center is
/// not identified and hill climbing only adds cost. Structured data separates
/// clearly: observed imbalances exceed 0.7 while uniform noise stays below 0.22.
fn has_pairwise_signal(wins: &[Vec<f64>], total_weight: f64) -> bool {
    let threshold = MIN_PAIRWISE_IMBALANCE * total_weight;
    for (first, row) in wins.iter().enumerate() {
        for (second, &wins_first) in row.iter().enumerate().skip(first + 1) {
            if (wins_first - wins[second][first]).abs() > threshold {
                return true;
            }
        }
    }
    false
}

fn counts_from_wins(wins: &[Vec<f64>], center: &[usize]) -> Vec<f64> {
    let n = center.len();
    let mut counts = vec![0.0; n.saturating_sub(1)];
    for stage in 0..n.saturating_sub(1) {
        let item = center[stage];
        counts[stage] = center[stage + 1..]
            .iter()
            .map(|&later| wins[later][item])
            .sum::<f64>();
    }
    counts
}

fn phi_from_counts(counts: &[f64], total_weight: f64) -> Vec<f64> {
    let n = counts.len() + 1;
    let total = total_weight.max(f64::MIN_POSITIVE);
    counts
        .iter()
        .enumerate()
        .map(|(stage, &count)| estimate_phi(count / total, n - stage - 1))
        .collect()
}

fn stage_contribution(count: f64, phi: f64, stage: usize, n: usize, total: f64) -> f64 {
    if phi == 0.0 {
        return 0.0;
    }
    count * phi.ln() - total * component_log_partition(phi, n - stage - 1)
}

fn contributions_from_counts(counts: &[f64], phi: &[f64], n: usize, total: f64) -> Vec<f64> {
    phi.iter()
        .enumerate()
        .map(|(stage, &parameter)| stage_contribution(counts[stage], parameter, stage, n, total))
        .collect()
}

fn log_likelihood_from_counts(counts: &[f64], phi: &[f64], total_weight: f64) -> f64 {
    contributions_from_counts(counts, phi, counts.len() + 1, total_weight)
        .into_iter()
        .sum()
}

fn prefix_wins(wins: &[Vec<f64>], order: &[usize]) -> Vec<Vec<f64>> {
    let n = order.len();
    let mut before = vec![vec![0.0_f64; n]; n + 1];
    for position in 0..n {
        for item in 0..n {
            before[position + 1][item] = before[position][item] + wins[order[position]][item];
        }
    }
    before
}

fn apply_move(order: &[usize], from: usize, to: usize) -> Vec<usize> {
    let mut moved = order.to_vec();
    let item = moved.remove(from);
    moved.insert(to, item);
    moved
}

struct MoveScorer<'a> {
    order: &'a [usize],
    wins: &'a [Vec<f64>],
    before: &'a [Vec<f64>],
    counts: &'a [f64],
    contributions: &'a [f64],
    total: f64,
    cache: &'a mut StageCache,
}

impl MoveScorer<'_> {
    fn stage_value(&mut self, stage: usize, count: f64, n: usize) -> f64 {
        self.cache.value(stage, count, n, self.total)
    }

    fn delta(&mut self, from: usize, to: usize) -> f64 {
        let order = self.order;
        let n = order.len();
        let item = order[from];
        let mut delta = 0.0;
        if from < to {
            for stage in from..to {
                let previous = if stage + 1 < self.counts.len() {
                    self.counts[stage + 1]
                } else {
                    0.0
                };
                let count = previous + self.wins[item][order[stage + 1]];
                delta += self.stage_value(stage, count, n) - self.contributions[stage];
            }
            if to < self.counts.len() {
                let count = self.before[n][item] - self.before[to + 1][item];
                delta += self.stage_value(to, count, n) - self.contributions[to];
            }
        } else {
            let count = self.before[from][item] - self.before[to][item] + self.before[n][item]
                - self.before[from + 1][item];
            delta += self.stage_value(to, count, n) - self.contributions[to];
            let last_stage = from.min(n - 2);
            for stage in (to + 1)..=last_stage {
                let count = self.counts[stage - 1] - self.wins[item][order[stage - 1]];
                delta += self.stage_value(stage, count, n) - self.contributions[stage];
            }
        }
        delta
    }
}

/// Memoizes stage contributions keyed by `(stage, inversion count)`.
///
/// Candidate moves share most of their intermediate inversion counts: moves
/// that start at the same position produce identical counts for every stage
/// they cross. Caching turns the repeated bisection solves into lookups while
/// returning exactly the same values.
struct StageCache {
    entries: HashMap<(usize, u64), f64>,
}

impl StageCache {
    const MAX_ENTRIES: usize = 1 << 20;

    fn new() -> Self {
        StageCache {
            entries: HashMap::new(),
        }
    }

    fn value(&mut self, stage: usize, count: f64, n: usize, total: f64) -> f64 {
        let key = (stage, count as u64);
        if let Some(&value) = self.entries.get(&key) {
            return value;
        }
        let phi = estimate_phi_with_steps(count / total, n - stage - 1, SEARCH_BISECTION_STEPS);
        let value = stage_contribution(count, phi, stage, n, total);
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.clear();
        }
        self.entries.insert(key, value);
        value
    }
}

fn refine_center(
    wins: &[Vec<f64>],
    total_weight: f64,
    initial: &[usize],
) -> (Vec<usize>, Vec<f64>) {
    let n = initial.len();
    let total = total_weight;
    let mut center = initial.to_vec();
    let mut counts = counts_from_wins(wins, &center);
    let mut phi = phi_from_counts(&counts, total_weight);
    if n <= 2 || !has_pairwise_signal(wins, total_weight) {
        return (center, phi);
    }
    let mut contributions = contributions_from_counts(&counts, &phi, n, total);
    let tolerance = 1e-9 * total.max(1.0);
    let mut cache = StageCache::new();
    for _ in 0..MAX_REFINEMENT_ROUNDS {
        let before = prefix_wins(wins, &center);
        let mut scorer = MoveScorer {
            order: &center,
            wins,
            before: &before,
            counts: &counts,
            contributions: &contributions,
            total,
            cache: &mut cache,
        };
        let mut best_delta = 0.0;
        let mut best_move = None;
        for from in 0..n {
            for to in 0..n {
                if from == to {
                    continue;
                }
                let delta = scorer.delta(from, to);
                if delta > best_delta + tolerance {
                    best_delta = delta;
                    best_move = Some((from, to));
                }
            }
        }
        let Some((from, to)) = best_move else {
            break;
        };
        center = apply_move(&center, from, to);
        counts = counts_from_wins(wins, &center);
        phi = phi_from_counts(&counts, total_weight);
        contributions = contributions_from_counts(&counts, &phi, n, total);
    }
    (center, phi)
}

#[cfg(test)]
mod tests {
    use super::{component_log_partition, expected_inversions};

    #[test]
    fn closed_form_partition_matches_direct_sum() {
        for phi in [1e-12_f64, 1e-8, 1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999_999] {
            for max in [0, 1, 2, 5, 10, 20, 50, 100, 200] {
                let direct: f64 = (0..=max).map(|k| phi.powi(k as i32)).sum::<f64>().ln();
                let actual = component_log_partition(phi, max);
                assert!(
                    (actual - direct).abs() < 1e-12,
                    "phi={phi}, max={max}, actual={actual}, direct={direct}"
                );
            }
        }
    }

    #[test]
    fn closed_form_expected_inversions_matches_direct_sum() {
        for phi in [1e-12_f64, 1e-8, 1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999_999] {
            for max in [0, 1, 2, 5, 10, 20, 50, 100, 200] {
                let weights: Vec<f64> = (0..=max).map(|k| phi.powi(k as i32)).collect();
                let direct = weights
                    .iter()
                    .enumerate()
                    .map(|(k, &weight)| k as f64 * weight)
                    .sum::<f64>()
                    / weights.iter().sum::<f64>();
                let actual = expected_inversions(phi, max);
                assert!(
                    (actual - direct).abs() < 1e-9,
                    "phi={phi}, max={max}, actual={actual}, direct={direct}"
                );
            }
        }
    }
}
