use crate::babington_smith::model::log_prob as babington_smith_log_prob;
use crate::constants::{EPS, NEUTRAL_PROBABILITY, SMOOTHING_COUNT};
use crate::ranking::{encode_partial_rankings, pairwise_wins, validate_weights};

#[derive(Clone, Debug)]
pub struct MallowsBradleyTerryFit {
    pub items: Vec<String>,
    pub abilities: Vec<f64>,
    pub probabilities: Vec<Vec<f64>>,
    pub n_rankings: usize,
    pub log_likelihood: f64,
}

pub fn fit(rankings: &[Vec<String>], weights: &[f64]) -> Result<MallowsBradleyTerryFit, String> {
    let (items, encoded) = encode_partial_rankings(rankings)?;
    validate_weights(weights, encoded.len())?;
    let m = items.len();
    let wins = pairwise_wins(&encoded, m, weights);

    let mut abilities: Vec<f64> = (0..m)
        .map(|first| {
            (0..m)
                .filter(|&second| second != first)
                .map(|second| wins[first][second])
                .sum::<f64>()
                + SMOOTHING_COUNT
        })
        .collect();
    let total: f64 = abilities.iter().sum();
    for ability in &mut abilities {
        *ability /= total;
    }

    let mut probabilities = vec![vec![NEUTRAL_PROBABILITY; m]; m];
    for first in 0..m {
        for second in first + 1..m {
            let estimate = abilities[first] / (abilities[first] + abilities[second]);
            probabilities[first][second] = estimate;
            probabilities[second][first] = 1.0 - estimate;
        }
    }

    let mut seen = vec![false; m];
    let mut tail = Vec::new();
    let log_likelihood = encoded
        .iter()
        .zip(weights)
        .map(|(ranking, &weight)| {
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
                for &second in &tail {
                    value += row[second].max(EPS).ln();
                }
            }
            weight * value
        })
        .sum();

    Ok(MallowsBradleyTerryFit {
        items,
        abilities,
        probabilities,
        n_rankings: encoded.len(),
        log_likelihood,
    })
}

pub fn log_prob(
    rankings: &[Vec<String>],
    items: &[String],
    probabilities: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    babington_smith_log_prob(rankings, items, probabilities)
}
