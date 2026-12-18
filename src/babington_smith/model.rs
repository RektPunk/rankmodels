use crate::constants::{
    EPS, MATCH_MATRIX_ITEMS, MIN_ITEMS, MIN_ITEMS_ERROR, NEUTRAL_PROBABILITY, SMOOTHING_COUNT,
};
use crate::ranking::{
    encode_partial_against, encode_partial_rankings, pairwise_wins, validate_weights,
};

const COMPLEMENT_TOL: f64 = 1e-8;

const MATRIX_SQUARE: &str = "probability matrix must be square";
const PAIR_PROB_RANGE: &str = "pairwise probabilities must be in (0, 1)";
const PAIR_PROB_COMPLEMENTARY: &str = "pairwise probabilities must be complementary";

#[derive(Clone, Debug)]
pub struct BabingtonSmithFit {
    pub items: Vec<String>,
    pub probabilities: Vec<Vec<f64>>,
    pub n_rankings: usize,
    pub log_likelihood: f64,
}

pub(crate) fn validate_probabilities(probabilities: &[Vec<f64>]) -> Result<(), String> {
    let m = probabilities.len();
    if m < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    if probabilities.iter().any(|row| row.len() != m) {
        return Err(MATRIX_SQUARE.to_string());
    }
    for (first, row) in probabilities.iter().enumerate() {
        for (second, &value) in row.iter().enumerate() {
            if !value.is_finite() || !(EPS..=1.0 - EPS).contains(&value) {
                return Err(PAIR_PROB_RANGE.to_string());
            }
            if first != second
                && (value + probabilities[second][first] - 1.0).abs() > COMPLEMENT_TOL
            {
                return Err(PAIR_PROB_COMPLEMENTARY.to_string());
            }
        }
    }
    Ok(())
}

pub fn fit(rankings: &[Vec<String>], weights: &[f64]) -> Result<BabingtonSmithFit, String> {
    let (items, encoded) = encode_partial_rankings(rankings)?;
    validate_weights(weights, encoded.len())?;
    let m = items.len();
    let wins = pairwise_wins(&encoded, m, weights);
    let mut probabilities = vec![vec![NEUTRAL_PROBABILITY; m]; m];
    for first in 0..m {
        for second in first + 1..m {
            let n_obs = wins[first][second] + wins[second][first];
            let estimate = if n_obs == 0.0 {
                NEUTRAL_PROBABILITY
            } else {
                (wins[first][second] + SMOOTHING_COUNT) / (n_obs + 1.0)
            };
            probabilities[first][second] = estimate;
            probabilities[second][first] = 1.0 - estimate;
        }
    }
    let terms = log_prob_encoded(&encoded, &probabilities)?;
    let log_likelihood = terms.iter().zip(weights).map(|(&v, &w)| v * w).sum();

    Ok(BabingtonSmithFit {
        items,
        probabilities,
        n_rankings: encoded.len(),
        log_likelihood,
    })
}

fn log_prob_encoded(
    encoded: &[Vec<usize>],
    probabilities: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    validate_probabilities(probabilities)?;
    let m = probabilities.len();
    let mut seen = vec![false; m];
    let mut tail = Vec::new();
    Ok(encoded
        .iter()
        .map(|ranking| {
            seen.fill(false);
            for &item in ranking {
                seen[item] = true;
            }
            tail.clear();
            if ranking.len() < m {
                tail.extend((0..m).filter(|&item| !seen[item]));
            }
            let mut value = 0.0;
            for (position, &first) in ranking.iter().enumerate() {
                let row = &probabilities[first];
                for &second in ranking.iter().skip(position + 1) {
                    value += row[second].max(EPS).ln();
                }
                // Top-k: every ranked item beats every unranked item.
                for &second in &tail {
                    value += row[second].max(EPS).ln();
                }
            }
            value
        })
        .collect())
}

pub fn log_prob(
    rankings: &[Vec<String>],
    items: &[String],
    probabilities: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    if items.len() != probabilities.len() {
        return Err(MATCH_MATRIX_ITEMS.to_string());
    }
    let encoded = encode_partial_against(rankings, items)?;
    log_prob_encoded(&encoded, probabilities)
}
