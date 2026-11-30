use std::cmp::Reverse;
use std::collections::HashMap;

use crate::mallows::common::{MAX_EXACT_ITEMS, MIN_ITEMS, log_partition, validate_ranking};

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
    let wins = pairwise_wins(&encoded, n_items);

    let (center_indices, distance) = if n_items <= MAX_EXACT_ITEMS {
        exact_center(&wins)
    } else {
        approximate_center(&wins, &encoded)
    };

    let center = center_indices
        .into_iter()
        .map(|index| items[index].clone())
        .collect();
    let phi = estimate_phi(distance as f64 / encoded.len() as f64, n_items);
    let log_likelihood = log_likelihood(distance, encoded.len(), n_items, phi);

    Ok(MallowsFit {
        center,
        phi,
        distance,
        log_likelihood,
    })
}

fn pairwise_wins(encoded: &[Vec<usize>], n_items: usize) -> Vec<Vec<u64>> {
    let mut wins = vec![vec![0_u64; n_items]; n_items];
    for ranking in encoded {
        for (position, &first) in ranking.iter().enumerate() {
            for &second in ranking.iter().skip(position + 1) {
                wins[first][second] += 1;
            }
        }
    }

    wins
}

fn exact_center(wins: &[Vec<u64>]) -> (Vec<usize>, u64) {
    let n_items = wins.len();
    let n_states = 1_usize << n_items;

    // Cost of appending `last` after every item in `previous`.
    let append_cost = |previous: usize, last: usize| -> u64 {
        let mut bits = previous;
        let mut total = 0_u64;
        while bits != 0 {
            let first = bits.trailing_zeros() as usize;
            total += wins[last][first];
            bits &= bits - 1;
        }
        total
    };

    // Subset DP for the exact Kemeny optimal ranking.
    let mut best_cost = vec![u64::MAX; n_states];
    let mut last_item = vec![usize::MAX; n_states];

    best_cost[0] = 0;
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

fn approximate_center(wins: &[Vec<u64>], encoded: &[Vec<usize>]) -> (Vec<usize>, u64) {
    let n_items = wins.len();
    let mut starts = vec![
        (0..n_items).collect(),
        positional_borda(encoded, n_items),
        wins_order(wins),
        greedy_order(wins),
    ];
    if n_items <= 64 {
        let mut data_starts: Vec<(u64, Vec<usize>)> = encoded
            .iter()
            .map(|ranking| (objective(ranking, wins), ranking.clone()))
            .collect();
        data_starts.sort_by_key(|(cost, order)| (*cost, order.clone()));
        for (_, order) in data_starts.into_iter().take(16) {
            starts.push(order);
        }
    }

    let max_sweeps = 128.min(n_items.max(8));

    let mut best_order = Vec::new();
    let mut best_cost = u64::MAX;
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

fn positional_borda(encoded: &[Vec<usize>], n_items: usize) -> Vec<usize> {
    let mut position_sums = vec![0_u64; n_items];
    for ranking in encoded {
        for (position, &item) in ranking.iter().enumerate() {
            position_sums[position] += item as u64;
        }
    }

    let mut positions: Vec<usize> = (0..n_items).collect();
    positions.sort_by_key(|&position| (position_sums[position], position));

    let mut center = vec![0_usize; n_items];
    for (rank, &position) in positions.iter().enumerate() {
        center[rank] = position;
    }

    center
}

fn wins_order(wins: &[Vec<u64>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..wins.len()).collect();
    order.sort_by_key(|&item| (Reverse(wins[item].iter().sum::<u64>()), item));
    order
}

fn greedy_order(wins: &[Vec<u64>]) -> Vec<usize> {
    let mut order = Vec::with_capacity(wins.len());
    for item in wins_order(wins) {
        if order.is_empty() {
            order.push(item);
            continue;
        }

        let mut best_position = 0;
        let mut best_cost = u64::MAX;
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

fn insertion_cost(order: &[usize], item: usize, position: usize, wins: &[Vec<u64>]) -> u64 {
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

fn objective(order: &[usize], wins: &[Vec<u64>]) -> u64 {
    let mut total = 0_u64;
    for (index, &first) in order.iter().enumerate() {
        for &second in order.iter().skip(index + 1) {
            total += wins[second][first];
        }
    }

    total
}

fn best_insertion(order: &[usize], wins: &[Vec<u64>]) -> Option<(u64, usize, usize)> {
    let n_items = order.len();
    let mut best = None;

    for from in 0..n_items {
        let item = order[from];
        let rest: Vec<usize> = order
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != from)
            .map(|(_, &other)| other)
            .collect();

        let mut prefix = vec![0_u64; rest.len() + 1];
        for (position, &placed) in rest.iter().enumerate() {
            prefix[position + 1] = prefix[position] + wins[item][placed];
        }
        let mut suffix = vec![0_u64; rest.len() + 1];
        for position in (0..rest.len()).rev() {
            suffix[position] = suffix[position + 1] + wins[rest[position]][item];
        }

        let current = prefix[from] + suffix[from];
        for position in 0..=rest.len() {
            let candidate = prefix[position] + suffix[position];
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
        }
    }

    best
}

fn improve_order(order: &mut Vec<usize>, wins: &[Vec<u64>], max_sweeps: usize) {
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

fn encode_rankings(rankings: &[Vec<String>]) -> Result<(Vec<String>, Vec<Vec<usize>>), String> {
    let first = rankings
        .first()
        .ok_or_else(|| "rankings must contain at least one ranking".to_string())?;
    if first.len() < MIN_ITEMS {
        return Err(format!(
            "Kendall Mallows evaluation supports at least {MIN_ITEMS} items"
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
