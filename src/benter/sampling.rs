use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::benter::model::{coefficient, validate_fitted};
use crate::constants::{MIN_ITEMS, MIN_ITEMS_ERROR};

fn sample_stage<R: RngExt + ?Sized>(
    beta: &[f64],
    alpha: f64,
    remaining: &[usize],
    rng: &mut R,
) -> usize {
    let mut maximum = f64::NEG_INFINITY;
    for &item in remaining {
        maximum = maximum.max(alpha * coefficient(beta, item));
    }
    let mut weights = Vec::with_capacity(remaining.len());
    let mut total = 0.0;
    for &item in remaining {
        let weight = (alpha * coefficient(beta, item) - maximum).exp();
        weights.push(weight);
        total += weight;
    }
    let target = rng.random::<f64>() * total;
    let mut cumulative = 0.0;
    for (index, &weight) in weights.iter().enumerate() {
        cumulative += weight;
        if target < cumulative {
            return index;
        }
    }
    remaining.len() - 1
}

pub fn sample(
    items: &[String],
    coefficients: &[f64],
    damping: &[f64],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    validate_fitted(coefficients, items, damping)?;
    if items.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }

    let mut beta = coefficients.to_vec();
    beta.push(0.0);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut draws = Vec::with_capacity(n_samples);

    for _ in 0..n_samples {
        let mut remaining: Vec<usize> = (0..items.len()).collect();
        let mut ranking = Vec::with_capacity(items.len());
        for stage in 0..items.len() - 1 {
            let alpha = damping.get(stage).copied().unwrap_or(1.0);
            let position = sample_stage(&beta, alpha, &remaining, &mut rng);
            let item = remaining.swap_remove(position);
            ranking.push(items[item].clone());
        }
        ranking.push(items[remaining[0]].clone());
        draws.push(ranking);
    }

    Ok(draws)
}
