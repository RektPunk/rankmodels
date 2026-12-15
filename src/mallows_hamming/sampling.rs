use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::constants::{MIN_ITEMS, MIN_ITEMS_ERROR, PHI_RANGE};
use crate::ranking::validate_unique;

fn log_add(left: f64, right: f64) -> f64 {
    if left == f64::NEG_INFINITY {
        return right;
    }
    if right == f64::NEG_INFINITY {
        return left;
    }
    let maximum = left.max(right);
    maximum + ((left - maximum).exp() + (right - maximum).exp()).ln()
}

fn log_factorials(n_items: usize) -> Vec<f64> {
    let mut values = vec![0.0; n_items + 1];
    for value in 2..=n_items {
        values[value] = values[value - 1] + (value as f64).ln();
    }
    values
}

fn log_derangements(n_items: usize) -> Vec<f64> {
    let mut values = vec![0.0; n_items + 1];
    if n_items >= 1 {
        values[1] = f64::NEG_INFINITY;
    }
    for value in 2..=n_items {
        values[value] = log_add(values[value - 1], values[value - 2]) + ((value - 1) as f64).ln();
    }
    values
}

fn sample_distance<R: RngExt + ?Sized>(log_weights: &[f64], rng: &mut R) -> usize {
    let maximum = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_weights
        .iter()
        .map(|weight| (weight - maximum).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let target = rng.random::<f64>() * total;
    let mut cumulative = 0.0;
    for (distance, &weight) in weights.iter().enumerate() {
        cumulative += weight;
        if target < cumulative {
            return distance;
        }
    }
    weights.len() - 1
}

fn shuffle<R: RngExt + ?Sized>(values: &mut [usize], rng: &mut R) {
    for index in (1..values.len()).rev() {
        let other = rng.random_range(0..=index);
        values.swap(index, other);
    }
}

fn sample_one<R: RngExt + ?Sized>(
    center: &[String],
    log_weights: &[f64],
    rng: &mut R,
) -> Vec<String> {
    let n_items = center.len();
    let distance = sample_distance(log_weights, rng);
    let mut successors: Vec<usize> = (0..n_items).collect();

    if distance > 1 {
        let mut remaining: Vec<usize> = (0..n_items).collect();
        let mut selected = Vec::with_capacity(distance);
        for _ in 0..distance {
            let index = rng.random_range(0..remaining.len());
            selected.push(remaining.swap_remove(index));
        }

        let mut derangement: Vec<usize> = (0..distance).collect();
        loop {
            shuffle(&mut derangement, rng);
            if derangement
                .iter()
                .enumerate()
                .all(|(position, &item)| position != item)
            {
                break;
            }
        }
        for (position, &from) in selected.iter().enumerate() {
            successors[from] = selected[derangement[position]];
        }
    }

    successors
        .into_iter()
        .map(|index| center[index].clone())
        .collect()
}

pub fn sample(
    center: &[String],
    phi: f64,
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    if center.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    if !phi.is_finite() || !(0.0..=1.0).contains(&phi) {
        return Err(PHI_RANGE.to_string());
    }
    validate_unique(center)?;

    let n_items = center.len();
    let factorials = log_factorials(n_items);
    let derangements = log_derangements(n_items);
    let log_phi = if phi == 0.0 { 0.0 } else { phi.ln() };
    let log_weights: Vec<f64> = (0..=n_items)
        .map(|distance| {
            if distance == 1 || (phi == 0.0 && distance > 0) {
                return f64::NEG_INFINITY;
            }
            factorials[n_items] - factorials[distance] - factorials[n_items - distance]
                + derangements[distance]
                + distance as f64 * log_phi
        })
        .collect();

    let mut rng = StdRng::seed_from_u64(seed);
    Ok((0..n_samples)
        .map(|_| sample_one(center, &log_weights, &mut rng))
        .collect())
}
