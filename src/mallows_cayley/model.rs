use crate::constants::{BISECTION_STEPS, MIN_ITEMS, MIN_ITEMS_ERROR, PHI_RANGE};
use crate::ranking::{encode_one, encode_rankings, index_items};

const EXACT_ITEM_LIMIT: usize = 8;
const MAX_SWEEPS: usize = 128;
const MIN_SWEEPS: usize = 8;
const DATA_STARTS: usize = 16;
const DATA_START_ITEM_LIMIT: usize = 64;
const RELOCATION_ITEM_LIMIT: usize = 10;

#[derive(Debug, PartialEq)]
pub struct MallowsCayleyFit {
    pub center: Vec<String>,
    pub phi: f64,
    pub distance: u64,
    pub log_likelihood: f64,
}

pub fn fit(rankings: &[Vec<String>]) -> Result<MallowsCayleyFit, String> {
    let (items, encoded) = encode_rankings(rankings)?;
    let n_items = items.len();

    let (center_indices, distance) = if n_items <= EXACT_ITEM_LIMIT {
        exact_center(&encoded, n_items)
    } else {
        approximate_center(&encoded, n_items)
    };

    let center = center_indices
        .into_iter()
        .map(|index| items[index].clone())
        .collect();
    let phi = estimate_phi(distance as f64 / encoded.len() as f64, n_items);
    let log_likelihood = log_likelihood(distance, encoded.len(), n_items, phi);

    Ok(MallowsCayleyFit {
        center,
        phi,
        distance,
        log_likelihood,
    })
}

pub fn log_prob(rankings: &[Vec<String>], center: &[String], phi: f64) -> Result<Vec<f64>, String> {
    if !phi.is_finite() || !(0.0..=1.0).contains(&phi) {
        return Err(PHI_RANGE.to_string());
    }
    if center.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    let center_positions = index_items(center)?;
    let log_z = log_partition(phi, center.len());
    let mut probabilities = Vec::with_capacity(rankings.len());
    for ranking in rankings {
        let positions = encode_one(ranking, &center_positions)?;
        let distance = cayley_distance(&positions);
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

/// Cayley distance from the central ranking: `n - number_of_cycles`.
fn cayley_distance(positions: &[usize]) -> u64 {
    let n_items = positions.len();
    let mut visited = vec![false; n_items];
    let mut cycles = 0_usize;
    for start in 0..n_items {
        if visited[start] {
            continue;
        }
        cycles += 1;
        let mut current = start;
        while !visited[current] {
            visited[current] = true;
            current = positions[current];
        }
    }
    (n_items - cycles) as u64
}

fn total_distance(encoded: &[Vec<usize>], order: &[usize]) -> u64 {
    let mut positions = vec![0_usize; order.len()];
    for (position, &item) in order.iter().enumerate() {
        positions[item] = position;
    }
    encoded
        .iter()
        .map(|ranking| {
            let mapped: Vec<usize> = ranking.iter().map(|&item| positions[item]).collect();
            cayley_distance(&mapped)
        })
        .sum()
}

fn exact_center(encoded: &[Vec<usize>], n_items: usize) -> (Vec<usize>, u64) {
    let mut order = vec![0_usize; n_items];
    let mut center_rank = vec![None; n_items];
    let mut best_order = Vec::new();
    let mut best_distance = u64::MAX;
    search_centers(
        &mut order,
        &mut center_rank,
        0,
        0,
        encoded,
        &mut best_order,
        &mut best_distance,
    );
    (best_order, best_distance)
}

/// Incremental cost of fixing one more leading center item. For each ranking,
/// follow the permutation from the newly fixed rank; hitting an unfixed item
/// means this item is not the largest in its cycle.
fn prefix_cost(encoded: &[Vec<usize>], center_rank: &[Option<usize>], position: usize) -> u64 {
    encoded
        .iter()
        .map(|ranking| {
            let mut current = position;
            loop {
                let item = ranking[current];
                match center_rank[item] {
                    None => return 1,
                    Some(rank) if rank == position => return 0,
                    Some(rank) => current = rank,
                }
            }
        })
        .sum()
}

fn search_centers(
    order: &mut [usize],
    center_rank: &mut [Option<usize>],
    position: usize,
    cost: u64,
    encoded: &[Vec<usize>],
    best_order: &mut Vec<usize>,
    best_distance: &mut u64,
) {
    if position == order.len() {
        *best_distance = cost;
        *best_order = order.to_vec();
        return;
    }

    for item in 0..order.len() {
        if center_rank[item].is_some() {
            continue;
        }
        order[position] = item;
        center_rank[item] = Some(position);
        let next_cost = cost + prefix_cost(encoded, center_rank, position);
        if next_cost < *best_distance {
            search_centers(
                order,
                center_rank,
                position + 1,
                next_cost,
                encoded,
                best_order,
                best_distance,
            );
        }
        center_rank[item] = None;
    }
}

fn approximate_center(encoded: &[Vec<usize>], n_items: usize) -> (Vec<usize>, u64) {
    let mut starts = vec![(0..n_items).collect(), positional_borda(encoded, n_items)];
    if n_items <= DATA_START_ITEM_LIMIT {
        let mut data_starts: Vec<(u64, Vec<usize>)> = encoded
            .iter()
            .map(|ranking| (total_distance(encoded, ranking), ranking.clone()))
            .collect();
        data_starts.sort_by_key(|(cost, order)| (*cost, order.clone()));
        for (_, order) in data_starts.into_iter().take(DATA_STARTS) {
            starts.push(order);
        }
    }

    let max_sweeps = MAX_SWEEPS.min(n_items.max(MIN_SWEEPS));
    let mut best_order = Vec::new();
    let mut best_cost = u64::MAX;
    for order in &mut starts {
        improve_order(order, encoded, max_sweeps);
        let cost = total_distance(encoded, order);
        if cost < best_cost || (cost == best_cost && *order < best_order) {
            best_cost = cost;
            best_order = order.clone();
        }
    }

    (best_order, best_cost)
}

fn positional_borda(encoded: &[Vec<usize>], n_items: usize) -> Vec<usize> {
    let mut position_sums = vec![0_u64; n_items];
    for ranking in encoded {
        for (position, &item) in ranking.iter().enumerate() {
            position_sums[item] += position as u64;
        }
    }
    let mut order: Vec<usize> = (0..n_items).collect();
    order.sort_by_key(|&item| (position_sums[item], item));
    order
}

fn improve_order(order: &mut Vec<usize>, encoded: &[Vec<usize>], max_sweeps: usize) {
    for _ in 0..max_sweeps {
        let Some((from, to)) = best_relocation(order, encoded) else {
            break;
        };
        let item = order.remove(from);
        order.insert(to, item);
    }
}

fn best_relocation(order: &[usize], encoded: &[Vec<usize>]) -> Option<(usize, usize)> {
    let n_items = order.len();
    let current = total_distance(encoded, order);
    let mut best_cost = current;
    let mut best_move = None;

    if n_items <= RELOCATION_ITEM_LIMIT {
        for from in 0..n_items {
            for to in 0..n_items {
                if from == to {
                    continue;
                }
                let mut candidate = order.to_vec();
                let item = candidate.remove(from);
                candidate.insert(to, item);
                let cost = total_distance(encoded, &candidate);
                if cost < best_cost {
                    best_cost = cost;
                    best_move = Some((from, to));
                }
            }
        }
    } else {
        for position in 0..n_items.saturating_sub(1) {
            let mut candidate = order.to_vec();
            candidate.swap(position, position + 1);
            let cost = total_distance(encoded, &candidate);
            if cost < best_cost {
                best_cost = cost;
                best_move = Some((position, position + 1));
            }
        }
    }

    best_move
}

fn estimate_phi(mean_distance: f64, n_items: usize) -> f64 {
    let uniform_mean = expected_distance(1.0, n_items);
    if mean_distance >= uniform_mean {
        return 1.0;
    }
    if mean_distance <= 0.0 {
        return 0.0;
    }
    let mut lower = 0.0;
    let mut upper = 1.0;
    for _ in 0..BISECTION_STEPS {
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
    (1..n_items)
        .map(|length| {
            let weight = length as f64 * phi;
            weight / (1.0 + weight)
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

fn log_partition(phi: f64, n_items: usize) -> f64 {
    (1..n_items)
        .map(|length| (1.0 + length as f64 * phi).ln())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::{cayley_distance, expected_distance};

    #[test]
    fn distance_counts_missing_cycles() {
        assert_eq!(cayley_distance(&[0, 1, 2]), 0);
        assert_eq!(cayley_distance(&[1, 0, 2]), 1);
        assert_eq!(cayley_distance(&[1, 2, 0]), 2);
    }

    #[test]
    fn uniform_expectation_matches_harmonic_cycles() {
        let harmonic: f64 = (1..=6).map(|value| 1.0 / value as f64).sum();
        assert!((expected_distance(1.0, 6) - (6.0 - harmonic)).abs() < 1e-12);
    }
}
