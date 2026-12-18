use crate::constants::{BISECTION_STEPS, MAX_EXACT_ITEMS, MIN_ITEMS, MIN_ITEMS_ERROR, PHI_RANGE};
use crate::ranking::{encode_one, encode_rankings, index_items, pairwise_wins, validate_weights};

const UNIFORM_PAIR_FACTOR: f64 = 4.0;
const MAX_SWEEPS: usize = 128;
const MIN_SWEEPS: usize = 8;
const DATA_STARTS: usize = 16;
const DATA_START_ITEM_LIMIT: usize = 64;

#[derive(Debug, PartialEq)]
pub struct MallowsFit {
    pub center: Vec<String>,
    pub phi: f64,
    pub distance: f64,
    pub log_likelihood: f64,
}

pub fn fit(rankings: &[Vec<String>], weights: &[f64]) -> Result<MallowsFit, String> {
    let (items, encoded) = encode_rankings(rankings)?;
    validate_weights(weights, encoded.len())?;
    let n_items = items.len();
    let total_weight: f64 = weights.iter().sum();
    let wins = pairwise_wins(&encoded, n_items, weights);

    let (center_indices, distance) = if n_items <= MAX_EXACT_ITEMS {
        exact_center(&wins)
    } else {
        approximate_center(&wins, &encoded, weights)
    };

    let center = center_indices
        .into_iter()
        .map(|index| items[index].clone())
        .collect();
    let phi = estimate_phi(distance / total_weight.max(f64::MIN_POSITIVE), n_items);
    let log_likelihood = log_likelihood(distance, total_weight, n_items, phi);

    Ok(MallowsFit {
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
    let mut tree = vec![0_usize; positions.len() + 1];
    let mut distance = 0;
    for (seen, &position) in positions.iter().enumerate() {
        let mut prefix_count = 0;
        let mut index = position + 1;
        while index > 0 {
            prefix_count += tree[index];
            index &= index - 1;
        }
        distance += seen - prefix_count;

        let mut index = position + 1;
        while index < tree.len() {
            tree[index] += 1;
            index += index & index.isolate_lowest_one();
        }
    }

    distance
}

fn exact_center(wins: &[Vec<f64>]) -> (Vec<usize>, f64) {
    let n_items = wins.len();
    let n_states = 1_usize << n_items;

    // Cost of appending `last` after every item in `previous`.
    let append_cost = |previous: usize, last: usize| -> f64 {
        let mut bits = previous;
        let mut total = 0.0_f64;
        while bits != 0 {
            let first = bits.trailing_zeros() as usize;
            total += wins[last][first];
            bits &= bits - 1;
        }
        total
    };

    // Subset DP for the exact Kemeny optimal ranking.
    let mut best_cost = vec![f64::INFINITY; n_states];
    let mut last_item = vec![usize::MAX; n_states];

    best_cost[0] = 0.0;
    for mask in 1..n_states {
        let mut remaining = mask;
        while remaining != 0 {
            let last = remaining.trailing_zeros() as usize;
            let previous = mask ^ (1_usize << last);
            let candidate = best_cost[previous] + append_cost(previous, last);
            if candidate < best_cost[mask] {
                best_cost[mask] = candidate;
                last_item[mask] = last;
            }
            remaining &= remaining - 1;
        }
    }

    let distance = best_cost[n_states - 1];
    let mut center = Vec::with_capacity(n_items);
    let mut mask = n_states - 1;
    while mask != 0 {
        let last = last_item[mask];
        center.push(last);
        mask ^= 1_usize << last;
    }
    center.reverse();

    (center, distance)
}

fn approximate_center(
    wins: &[Vec<f64>],
    encoded: &[Vec<usize>],
    weights: &[f64],
) -> (Vec<usize>, f64) {
    let n_items = wins.len();
    let mut starts = vec![
        (0..n_items).collect(),
        positional_borda(encoded, weights, n_items),
        wins_order(wins),
        greedy_order(wins),
    ];
    if n_items <= DATA_START_ITEM_LIMIT {
        let mut data_starts: Vec<(f64, Vec<usize>)> = encoded
            .iter()
            .map(|ranking| (objective(ranking, wins), ranking.clone()))
            .collect();
        data_starts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then_with(|| a.1.cmp(&b.1)));
        for (_, order) in data_starts.into_iter().take(DATA_STARTS) {
            starts.push(order);
        }
    }

    let max_sweeps = MAX_SWEEPS.min(n_items.max(MIN_SWEEPS));

    let mut best_order = Vec::new();
    let mut best_cost = f64::INFINITY;
    for order in &mut starts {
        improve_order(order, wins, max_sweeps);
        let cost = objective(order, wins);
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

fn wins_order(wins: &[Vec<f64>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..wins.len()).collect();
    order.sort_by(|&a, &b| {
        wins[b]
            .iter()
            .sum::<f64>()
            .partial_cmp(&wins[a].iter().sum::<f64>())
            .unwrap()
            .then_with(|| a.cmp(&b))
    });
    order
}

fn greedy_order(wins: &[Vec<f64>]) -> Vec<usize> {
    let mut order = Vec::with_capacity(wins.len());
    for item in wins_order(wins) {
        if order.is_empty() {
            order.push(item);
            continue;
        }

        let mut best_position = 0;
        let mut best_cost = f64::INFINITY;
        for position in 0..=order.len() {
            let cost = insertion_cost(&order, item, position, wins);
            if cost < best_cost {
                best_cost = cost;
                best_position = position;
            }
        }
        order.insert(best_position, item);
    }

    order
}

fn insertion_cost(order: &[usize], item: usize, position: usize, wins: &[Vec<f64>]) -> f64 {
    order
        .iter()
        .enumerate()
        .map(|(index, &placed)| {
            if index < position {
                wins[item][placed]
            } else {
                wins[placed][item]
            }
        })
        .sum()
}

fn objective(order: &[usize], wins: &[Vec<f64>]) -> f64 {
    let mut total = 0.0_f64;
    for (index, &first) in order.iter().enumerate() {
        for &second in order.iter().skip(index + 1) {
            total += wins[second][first];
        }
    }

    total
}

fn best_insertion(order: &[usize], wins: &[Vec<f64>]) -> Option<(f64, usize, usize)> {
    let n_items = order.len();
    let mut best = None;

    for from in 0..n_items {
        let item = order[from];
        let mut suffix = 0.0_f64;
        for (index, &placed) in order.iter().enumerate() {
            if index != from {
                suffix += wins[placed][item];
            }
        }
        let current = order[..from]
            .iter()
            .map(|&placed| wins[item][placed])
            .sum::<f64>()
            + order[from + 1..]
                .iter()
                .map(|&placed| wins[placed][item])
                .sum::<f64>();
        let mut prefix = 0.0_f64;
        for position in 0..n_items {
            let candidate = prefix + suffix;
            if candidate < current {
                let delta = current - candidate;
                let key = (from, position);
                let better = match best {
                    Some((best_delta, best_from, best_to)) => {
                        delta > best_delta || (delta == best_delta && key < (best_from, best_to))
                    }
                    None => true,
                };
                if better {
                    best = Some((delta, from, position));
                }
            }
            if position + 1 < n_items {
                let placed = order[position + usize::from(position >= from)];
                prefix += wins[item][placed];
                suffix -= wins[placed][item];
            }
        }
    }

    best
}

fn improve_order(order: &mut Vec<usize>, wins: &[Vec<f64>], max_sweeps: usize) {
    for _ in 0..max_sweeps {
        match best_insertion(order, wins) {
            Some((_, from, to)) => {
                let item = order.remove(from);
                order.insert(to, item);
            }
            None => break,
        }
    }
}

fn estimate_phi(mean_distance: f64, n_items: usize) -> f64 {
    let uniform_mean = (n_items * (n_items - 1)) as f64 / UNIFORM_PAIR_FACTOR;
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
    let mut power = 1.0;
    let mut denominator = 1.0;
    let mut numerator = 0.0;
    let mut total = 0.0;
    for length in 1..=n_items {
        if length > 1 {
            let distance = (length - 1) as f64;
            power *= phi;
            denominator += power;
            numerator += distance * power;
        }
        total += numerator / denominator;
    }

    total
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
    let mut power = 1.0;
    let mut sum = 1.0;
    let mut total = 0.0;
    for length in 1..=n_items {
        if length > 1 {
            power *= phi;
            sum += power;
        }
        total += sum.ln();
    }

    total
}

#[cfg(test)]
mod tests {
    use super::positional_borda;

    #[test]
    fn positional_borda_orders_items_by_position_sum() {
        // Item 2 is always first, item 0 second, item 1 last.
        let rows = vec![vec![2, 0, 1], vec![2, 0, 1]];
        assert_eq!(positional_borda(&rows, &[1.0, 1.0], 3), vec![2, 0, 1]);

        // Position sums: item 0 -> 1, item 1 -> 3, item 2 -> 5.
        let rows = vec![vec![0, 1, 2], vec![0, 2, 1], vec![1, 0, 2]];
        assert_eq!(positional_borda(&rows, &[1.0, 1.0, 1.0], 3), vec![0, 1, 2]);
    }
}
