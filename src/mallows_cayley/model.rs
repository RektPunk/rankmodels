use crate::constants::{BISECTION_STEPS, MIN_ITEMS, MIN_ITEMS_ERROR, PHI_RANGE};
use crate::ranking::{encode_one, encode_rankings, index_items};

const EXACT_ITEM_LIMIT: usize = 8;
const MAX_SWEEPS: usize = 128;
const DATA_STARTS: usize = 16;
const DATA_START_ITEM_LIMIT: usize = 64;
const RELOCATION_ITEM_LIMIT: usize = 10;

#[derive(Debug, PartialEq)]
pub struct MallowsCayleyFit {
    pub center: Vec<String>,
    pub phi: f64,
    pub distance: f64,
    pub log_likelihood: f64,
}

struct DistanceWorkspace {
    positions: Vec<usize>,
    mapped: Vec<usize>,
    visited: Vec<bool>,
}

impl DistanceWorkspace {
    fn new(n_items: usize) -> Self {
        Self {
            positions: vec![0; n_items],
            mapped: vec![0; n_items],
            visited: vec![false; n_items],
        }
    }
}

pub fn fit(rankings: &[Vec<String>], weights: &[f64]) -> Result<MallowsCayleyFit, String> {
    let (items, encoded) = encode_rankings(rankings)?;
    crate::ranking::validate_weights(weights, encoded.len())?;
    let n_items = items.len();
    let total_weight: f64 = weights.iter().sum();

    let (center_indices, distance) = if n_items <= EXACT_ITEM_LIMIT {
        exact_center(&encoded, weights, n_items)
    } else {
        approximate_center(&encoded, weights, n_items)
    };

    let center = center_indices
        .into_iter()
        .map(|index| items[index].clone())
        .collect();
    let phi = estimate_phi(distance / total_weight.max(f64::MIN_POSITIVE), n_items);
    let log_likelihood = log_likelihood(distance, total_weight, n_items, phi);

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
    let mut visited = vec![false; center.len()];

    for ranking in rankings {
        let positions = encode_one(ranking, &center_positions)?;
        let distance = cayley_distance(&positions, &mut visited);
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
fn cayley_distance(positions: &[usize], visited: &mut [bool]) -> u64 {
    let n_items = positions.len();
    visited.fill(false);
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

fn total_distance(
    encoded: &[Vec<usize>],
    weights: &[f64],
    order: &[usize],
    workspace: &mut DistanceWorkspace,
) -> f64 {
    let DistanceWorkspace {
        positions,
        mapped,
        visited,
    } = workspace;

    for (position, &item) in order.iter().enumerate() {
        positions[item] = position;
    }
    encoded
        .iter()
        .zip(weights)
        .map(|(ranking, &weight)| {
            for (index, &item) in ranking.iter().enumerate() {
                mapped[index] = positions[item];
            }
            weight * cayley_distance(mapped, visited) as f64
        })
        .sum()
}

fn exact_center(encoded: &[Vec<usize>], weights: &[f64], n_items: usize) -> (Vec<usize>, f64) {
    let mut order = vec![0_usize; n_items];
    let mut center_rank = vec![None; n_items];
    let mut best_order = Vec::new();
    let mut best_distance = f64::INFINITY;
    let mut state = SearchState {
        order: &mut order,
        center_rank: &mut center_rank,
        encoded,
        weights,
        best_order: &mut best_order,
        best_distance: &mut best_distance,
    };
    search_centers(&mut state, 0, 0.0);
    (best_order, best_distance)
}

/// Incremental cost of fixing one more leading center item.
/// For each ranking, follow the permutation from the newly fixed rank;
/// hitting an unfixed item means this item is not the largest in its cycle.
fn prefix_cost(
    encoded: &[Vec<usize>],
    weights: &[f64],
    center_rank: &[Option<usize>],
    position: usize,
) -> f64 {
    encoded
        .iter()
        .zip(weights)
        .map(|(ranking, &weight)| {
            let mut current = position;
            let cost: u64 = loop {
                let item = ranking[current];
                match center_rank[item] {
                    None => break 1,
                    Some(rank) if rank == position => break 0,
                    Some(rank) => current = rank,
                }
            };
            weight * cost as f64
        })
        .sum()
}

struct SearchState<'a> {
    order: &'a mut [usize],
    center_rank: &'a mut [Option<usize>],
    encoded: &'a [Vec<usize>],
    weights: &'a [f64],
    best_order: &'a mut Vec<usize>,
    best_distance: &'a mut f64,
}

fn search_centers(state: &mut SearchState<'_>, position: usize, cost: f64) {
    if position == state.order.len() {
        *state.best_distance = cost;
        state.best_order.clear();
        state.best_order.extend_from_slice(state.order);
        return;
    }

    for item in 0..state.order.len() {
        if state.center_rank[item].is_some() {
            continue;
        }
        state.order[position] = item;
        state.center_rank[item] = Some(position);
        let next_cost =
            cost + prefix_cost(state.encoded, state.weights, state.center_rank, position);
        if next_cost < *state.best_distance {
            search_centers(state, position + 1, next_cost);
        }
        state.center_rank[item] = None;
    }
}

fn approximate_center(
    encoded: &[Vec<usize>],
    weights: &[f64],
    n_items: usize,
) -> (Vec<usize>, f64) {
    let mut starts = vec![
        (0..n_items).collect(),
        positional_borda(encoded, weights, n_items),
    ];
    let mut workspace = DistanceWorkspace::new(n_items);

    if n_items <= DATA_START_ITEM_LIMIT {
        let step = encoded.len().div_ceil(DATA_STARTS);
        let mut data_starts: Vec<(f64, Vec<usize>)> = encoded
            .iter()
            .step_by(step)
            .take(DATA_STARTS)
            .map(|ranking| {
                (
                    total_distance(encoded, weights, ranking, &mut workspace),
                    ranking.clone(),
                )
            })
            .collect();
        data_starts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then_with(|| a.1.cmp(&b.1)));

        for (_, order) in data_starts {
            starts.push(order);
        }
    }

    let max_sweeps = MAX_SWEEPS.min(n_items);
    let mut best_order = Vec::new();
    let mut best_cost = f64::INFINITY;
    for order in &mut starts {
        improve_order(order, encoded, weights, max_sweeps, &mut workspace);
        let cost = total_distance(encoded, weights, order, &mut workspace);
        if cost < best_cost || (cost == best_cost && *order < best_order) {
            best_cost = cost;
            best_order = order.clone();
        }
    }

    (best_order, best_cost)
}

fn positional_borda(encoded: &[Vec<usize>], weights: &[f64], n_items: usize) -> Vec<usize> {
    let mut position_sums = vec![0.0_f64; n_items];
    for (ranking, &weight) in encoded.iter().zip(weights) {
        for (position, &item) in ranking.iter().enumerate() {
            position_sums[item] += weight * position as f64;
        }
    }
    let mut order: Vec<usize> = (0..n_items).collect();
    order.sort_by(|&a, &b| {
        position_sums[a]
            .partial_cmp(&position_sums[b])
            .unwrap()
            .then_with(|| a.cmp(&b))
    });
    order
}

fn improve_order(
    order: &mut Vec<usize>,
    encoded: &[Vec<usize>],
    weights: &[f64],
    max_sweeps: usize,
    workspace: &mut DistanceWorkspace,
) {
    for _ in 0..max_sweeps {
        let Some((from, to)) = best_relocation(order, encoded, weights, workspace) else {
            break;
        };
        let item = order.remove(from);
        order.insert(to, item);
    }
}

fn best_relocation(
    order: &mut [usize],
    encoded: &[Vec<usize>],
    weights: &[f64],
    workspace: &mut DistanceWorkspace,
) -> Option<(usize, usize)> {
    let n_items = order.len();
    let current = total_distance(encoded, weights, order, workspace);
    let mut best_cost = current;
    let mut best_move = None;

    if n_items <= RELOCATION_ITEM_LIMIT {
        for from in 0..n_items {
            for to in 0..n_items {
                if from == to {
                    continue;
                }
                let item = order[from];
                if from < to {
                    order.copy_within(from + 1..=to, from);
                } else {
                    order.copy_within(to..from, to + 1);
                }
                order[to] = item;
                let cost = total_distance(encoded, weights, order, workspace);
                if cost < best_cost {
                    best_cost = cost;
                    best_move = Some((from, to));
                }
                if from < to {
                    order.copy_within(from..to, from + 1);
                } else {
                    order.copy_within(to + 1..=from, to);
                }
                order[from] = item;
            }
        }
    } else {
        for position in 0..n_items.saturating_sub(1) {
            order.swap(position, position + 1);
            let cost = total_distance(encoded, weights, order, workspace);
            if cost < best_cost {
                best_cost = cost;
                best_move = Some((position, position + 1));
            }
            order.swap(position, position + 1);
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

fn log_likelihood(distance: f64, total_weight: f64, n_items: usize, phi: f64) -> f64 {
    if phi == 0.0 {
        return if distance.abs() <= 1e-12 {
            0.0
        } else {
            f64::NEG_INFINITY
        };
    }
    distance * phi.ln() - total_weight * log_partition(phi, n_items)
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
        let mut visited = vec![false; 3];

        assert_eq!(cayley_distance(&[0, 1, 2], &mut visited), 0);
        assert_eq!(cayley_distance(&[1, 0, 2], &mut visited), 1);
        assert_eq!(cayley_distance(&[1, 2, 0], &mut visited), 2);
    }

    #[test]
    fn uniform_expectation_matches_harmonic_cycles() {
        let harmonic: f64 = (1..=6).map(|value| 1.0 / value as f64).sum();
        assert!((expected_distance(1.0, 6) - (6.0 - harmonic)).abs() < 1e-12);
    }
}
