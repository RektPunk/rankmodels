use std::collections::HashMap;

use crate::mallows::common::{MAX_EXACT_ITEMS, MIN_EXACT_ITEMS, log_partition, validate_ranking};

#[derive(Debug, PartialEq)]
pub struct MallowsFit {
    pub center: Vec<String>,
    pub phi: f64,
    pub distance: u64,
    pub log_likelihood: f64,
}

pub fn fit(rankings: &[Vec<String>]) -> Result<MallowsFit, String> {
    let (items, encoded) = encode_rankings(rankings)?;
    let n_items = items.len();
    let n_states = 1_usize << n_items;

    // Count pairwise preferences.
    let mut wins = vec![vec![0_u64; n_items]; n_items];
    for ranking in &encoded {
        for (position, &first) in ranking.iter().enumerate() {
            for &second in ranking.iter().skip(position + 1) {
                wins[first][second] += 1;
            }
        }
    }

    // Precompute the cost of appending each item to a subset.
    let mut append_cost = vec![0_u64; n_states * n_items];
    for mask in 1..n_states {
        let bit = mask.trailing_zeros() as usize;
        let previous = mask & (mask - 1);
        let current_offset = mask * n_items;
        let previous_offset = previous * n_items;
        for last in 0..n_items {
            append_cost[current_offset + last] =
                append_cost[previous_offset + last] + wins[last][bit];
        }
    }

    // Subset DP for the exact Kemeny optimal ranking.
    let mut best_cost = vec![u64::MAX; n_states];
    let mut last_item = vec![usize::MAX; n_states];

    best_cost[0] = 0;
    for mask in 1..n_states {
        let mut remaining = mask;
        while remaining != 0 {
            let last = remaining.trailing_zeros() as usize;
            let previous = mask ^ (1_usize << last);
            let candidate = best_cost[previous] + append_cost[previous * n_items + last];
            if candidate < best_cost[mask] {
                best_cost[mask] = candidate;
                last_item[mask] = last;
            }
            remaining &= remaining - 1;
        }
    }

    // Reconstruct the optimal center ranking.
    let distance = best_cost[n_states - 1];
    let mut center = Vec::with_capacity(n_items);
    let mut mask = n_states - 1;
    while mask != 0 {
        let last = last_item[mask];
        center.push(items[last].clone());
        mask ^= 1_usize << last;
    }
    center.reverse();

    // Estimate dispersion parameter.
    let phi = estimate_phi(distance as f64 / encoded.len() as f64, n_items);
    let log_likelihood = log_likelihood(distance, encoded.len(), n_items, phi);

    Ok(MallowsFit {
        center,
        phi,
        distance,
        log_likelihood,
    })
}

fn encode_rankings(rankings: &[Vec<String>]) -> Result<(Vec<String>, Vec<Vec<usize>>), String> {
    let first = rankings
        .first()
        .ok_or_else(|| "rankings must contain at least one ranking".to_string())?;
    if first.len() < MIN_EXACT_ITEMS {
        return Err(format!(
            "exact Kendall Mallows evaluation supports at least {MIN_EXACT_ITEMS} items"
        ));
    }
    if first.len() > MAX_EXACT_ITEMS {
        return Err(format!(
            "exact Kendall Mallows evaluation supports at most {MAX_EXACT_ITEMS} items"
        ));
    }

    let mut items = first.clone();
    items.sort();
    if items.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("rankings must not contain duplicate items".to_string());
    }
    let item_index: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(index, item)| (item.as_str(), index))
        .collect();
    let encoded = rankings
        .iter()
        .map(|ranking| {
            validate_ranking(ranking, &item_index)?;

            Ok(ranking
                .iter()
                .map(|item| item_index[item.as_str()])
                .collect())
        })
        .collect::<Result<Vec<Vec<usize>>, String>>()?;

    Ok((items, encoded))
}

fn estimate_phi(mean_distance: f64, n_items: usize) -> f64 {
    let uniform_mean = (n_items * (n_items - 1)) as f64 / 4.0;
    if mean_distance >= uniform_mean {
        return 1.0;
    }
    if mean_distance <= 0.0 {
        return 0.0;
    }
    let mut lower = 0.0;
    let mut upper = 1.0;
    for _ in 0..64 {
        let midpoint = (lower + upper) / 2.0;
        if expected_distance(midpoint, n_items) < mean_distance {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }

    (lower + upper) / 2.0
}

fn expected_distance(phi: f64, n_items: usize) -> f64 {
    (1..=n_items)
        .map(|length| {
            let mut power = 1.0;
            let mut denominator = 1.0;
            let mut numerator = 0.0;
            for distance in 1..length {
                power *= phi;
                denominator += power;
                numerator += distance as f64 * power;
            }

            numerator / denominator
        })
        .sum()
}

fn log_likelihood(distance: u64, n_rankings: usize, n_items: usize, phi: f64) -> f64 {
    if phi == 0.0 {
        return if distance == 0 {
            0.0
        } else {
            f64::NEG_INFINITY
        };
    }

    distance as f64 * phi.ln() - n_rankings as f64 * log_partition(phi, n_items)
}
