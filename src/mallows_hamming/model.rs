use crate::constants::{BISECTION_STEPS, MIN_ITEMS, MIN_ITEMS_ERROR, PHI_RANGE};
use crate::ranking::{encode_one, encode_rankings, index_items};

#[derive(Debug, PartialEq)]
pub struct MallowsHammingFit {
    pub center: Vec<String>,
    pub phi: f64,
    pub distance: f64,
    pub log_likelihood: f64,
}

pub fn fit(rankings: &[Vec<String>], weights: &[f64]) -> Result<MallowsHammingFit, String> {
    let (items, encoded) = encode_rankings(rankings)?;
    crate::ranking::validate_weights(weights, encoded.len())?;
    let n_items = items.len();
    let total_weight: f64 = weights.iter().sum();

    let frequencies = position_frequencies(&encoded, weights, n_items);
    let center_indices = assignment_center(&frequencies);
    let matches: f64 = center_indices
        .iter()
        .enumerate()
        .map(|(position, &item)| frequencies[position][item])
        .sum();
    let distance = total_weight * n_items as f64 - matches;

    let center = center_indices
        .into_iter()
        .map(|index| items[index].clone())
        .collect();
    let phi = estimate_phi(distance / total_weight.max(f64::MIN_POSITIVE), n_items);
    let log_likelihood = log_likelihood(distance, total_weight, n_items, phi);

    Ok(MallowsHammingFit {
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
        let distance = hamming_distance(&positions);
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

/// Hamming distance from the central ranking: number of misplaced items.
fn hamming_distance(positions: &[usize]) -> u64 {
    positions
        .iter()
        .enumerate()
        .filter(|(position, item)| *position != **item)
        .count() as u64
}

fn position_frequencies(encoded: &[Vec<usize>], weights: &[f64], n_items: usize) -> Vec<Vec<f64>> {
    let mut frequencies = vec![vec![0.0_f64; n_items]; n_items];
    for (ranking, &weight) in encoded.iter().zip(weights) {
        for (position, &item) in ranking.iter().enumerate() {
            frequencies[position][item] += weight;
        }
    }
    frequencies
}

/// Maximum-weight assignment of items to center positions, solved as a
/// minimum-cost assignment on `max_frequency - frequency`.
fn assignment_center(frequencies: &[Vec<f64>]) -> Vec<usize> {
    let max_frequency = frequencies
        .iter()
        .flatten()
        .copied()
        .fold(0.0_f64, f64::max);
    hungarian(frequencies, max_frequency)
}

/// O(n^3) Hungarian algorithm with potentials.
/// Returns the row assigned to each column.
fn hungarian(frequencies: &[Vec<f64>], max_frequency: f64) -> Vec<usize> {
    let n_items = frequencies.len();
    let mut row_potential = vec![0_i64; n_items + 1];
    let mut column_potential = vec![0_i64; n_items + 1];
    let mut row_for_column = vec![0_usize; n_items + 1];
    let mut way = vec![0_usize; n_items + 1];

    let mut minimum = vec![i64::MAX; n_items + 1];
    let mut used = vec![false; n_items + 1];
    for row in 1..=n_items {
        row_for_column[0] = row;
        minimum.fill(i64::MAX);
        used.fill(false);

        let mut column = 0;

        loop {
            used[column] = true;
            let current_row = row_for_column[column];
            let mut delta = i64::MAX;
            let mut next_column = 0;

            for candidate in 1..=n_items {
                if used[candidate] {
                    continue;
                }

                let cost = ((max_frequency - frequencies[current_row - 1][candidate - 1])
                    * 1_000_000.0)
                    .round() as i64;

                let reduced = cost - row_potential[current_row] - column_potential[candidate];

                if reduced < minimum[candidate] {
                    minimum[candidate] = reduced;
                    way[candidate] = column;
                }

                if minimum[candidate] < delta {
                    delta = minimum[candidate];
                    next_column = candidate;
                }
            }

            for candidate in 0..=n_items {
                if used[candidate] {
                    row_potential[row_for_column[candidate]] += delta;
                    column_potential[candidate] -= delta;
                } else if candidate != 0 {
                    minimum[candidate] -= delta;
                }
            }

            column = next_column;
            if row_for_column[column] == 0 {
                break;
            }
        }

        loop {
            let previous = way[column];
            row_for_column[column] = row_for_column[previous];
            column = previous;
            if column == 0 {
                break;
            }
        }
    }

    let mut column_for_row = vec![0_usize; n_items];
    for (column, &row) in row_for_column[1..].iter().enumerate() {
        column_for_row[row - 1] = column;
    }

    column_for_row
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
    if phi == 0.0 {
        return 0.0;
    }
    let match_probability = (log_partition(phi, n_items - 1) - log_partition(phi, n_items)).exp();
    n_items as f64 * (1.0 - match_probability)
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

/// `Z_n(phi) = n! phi^n sum_j ((1 - phi) / phi)^j / j!`.
fn log_partition(phi: f64, n_items: usize) -> f64 {
    if n_items <= 1 || phi == 0.0 {
        return 0.0;
    }

    let log_factorial_n = log_factorial(n_items);
    if phi == 1.0 {
        return log_factorial_n;
    }

    let ratio = ((1.0 - phi) / phi).ln();
    let mut log_sum = 0.0;
    let mut log_factorial = 0.0;
    for count in 1..=n_items {
        log_factorial += (count as f64).ln();

        let term = count as f64 * ratio - log_factorial;
        log_sum = log_add_exp(log_sum, term);
    }

    log_factorial_n + n_items as f64 * phi.ln() + log_sum
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    let maximum = a.max(b);
    if maximum == f64::NEG_INFINITY {
        return maximum;
    }

    maximum + ((a - maximum).exp() + (b - maximum).exp()).ln()
}

fn log_factorial(value: usize) -> f64 {
    (2..=value).map(|number| (number as f64).ln()).sum()
}

#[cfg(test)]
mod tests {
    use super::{assignment_center, expected_distance, hamming_distance, log_partition};

    #[test]
    fn distance_counts_misplaced_items() {
        assert_eq!(hamming_distance(&[0, 1, 2]), 0);
        assert_eq!(hamming_distance(&[1, 0, 2]), 2);
        assert_eq!(hamming_distance(&[2, 1, 0]), 2);
    }

    #[test]
    fn hungarian_matches_brute_force_assignment() {
        let costs = vec![vec![3, 0, 1], vec![2, 4, 0], vec![1, 2, 3]];
        let max_cost = 4;

        let frequencies: Vec<Vec<f64>> = costs
            .iter()
            .map(|row| row.iter().map(|&cost| (max_cost - cost) as f64).collect())
            .collect();

        let assignment = assignment_center(&frequencies);
        let cost: i64 = assignment
            .iter()
            .enumerate()
            .map(|(row, &column)| costs[row][column])
            .sum();
        assert_eq!(cost, 1);
    }

    #[test]
    fn partition_matches_derangement_counts() {
        for phi in [0.0_f64, 0.2, 0.7, 1.0] {
            let direct = (0..=4)
                .map(|mismatch| {
                    let count = match mismatch {
                        0 => 1.0,
                        1 => 0.0,
                        2 => 6.0,
                        3 => 8.0,
                        4 => 9.0,
                        _ => unreachable!(),
                    };
                    count * phi.powi(mismatch as i32)
                })
                .sum::<f64>();
            assert!((log_partition(phi, 4).exp() - direct).abs() < 1e-12);
        }
    }

    #[test]
    fn uniform_expectation_is_n_minus_one() {
        assert!((expected_distance(1.0, 6) - 5.0).abs() < 1e-12);
    }
}
