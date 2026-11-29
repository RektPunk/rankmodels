use std::collections::HashMap;

use crate::mallows::common::{MAX_EXACT_ITEMS, MIN_EXACT_ITEMS, log_partition, validate_ranking};

pub fn log_prob(rankings: &[Vec<String>], center: &[String], phi: f64) -> Result<Vec<f64>, String> {
    if !phi.is_finite() || !(0.0..=1.0).contains(&phi) {
        return Err("phi must be a finite number in [0, 1]".to_string());
    }
    if center.len() < MIN_EXACT_ITEMS {
        return Err(format!(
            "exact Kendall Mallows evaluation supports at least {MIN_EXACT_ITEMS} items"
        ));
    }
    if center.len() > MAX_EXACT_ITEMS {
        return Err(format!(
            "exact Kendall Mallows evaluation supports at most {MAX_EXACT_ITEMS} items"
        ));
    }
    let mut center_positions = HashMap::with_capacity(center.len());
    for (position, item) in center.iter().enumerate() {
        if center_positions.insert(item.as_str(), position).is_some() {
            return Err("center ranking contains duplicate items".to_string());
        }
    }
    let log_z = log_partition(phi, center.len());
    let mut positions = Vec::with_capacity(center.len());
    let mut probabilities = Vec::with_capacity(rankings.len());
    for ranking in rankings {
        validate_ranking(ranking, &center_positions)?;
        positions.clear();
        positions.extend(ranking.iter().map(|item| center_positions[item.as_str()]));
        let distance = kendall_distance_from_positions(&positions);
        let log_probability = if phi == 0.0 {
            if distance == 0 {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        } else {
            distance as f64 * phi.ln() - log_z
        };
        probabilities.push(log_probability);
    }

    Ok(probabilities)
}

fn kendall_distance_from_positions(positions: &[usize]) -> usize {
    let mut distance = 0;
    for i in 0..positions.len() {
        for j in i + 1..positions.len() {
            distance += usize::from(positions[i] > positions[j]);
        }
    }

    distance
}
