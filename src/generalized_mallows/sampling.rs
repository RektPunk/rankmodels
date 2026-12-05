use rand::{RngExt, SeedableRng, rngs::StdRng};

use super::model::validate;
use crate::constants::MIN_ITEMS;

pub fn sample(
    center: &[String],
    phi: &[f64],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    validate(center, phi)?;
    if center.len() < MIN_ITEMS {
        return Err("Generalized Mallows supports at least 2 items".into());
    }
    let mut rng = StdRng::seed_from_u64(seed);
    Ok((0..n_samples)
        .map(|_| {
            let mut ranking = vec![center[center.len() - 1].clone()];
            for stage in (0..phi.len()).rev() {
                let parameter = phi[stage];
                let max = ranking.len();
                let weights: Vec<f64> = (0..=max).map(|k| parameter.powi(k as i32)).collect();
                let target = rng.random::<f64>() * weights.iter().sum::<f64>();
                let mut cumulative = 0.0;
                let mut inversions = max;
                for (k, weight) in weights.iter().enumerate() {
                    cumulative += weight;
                    if target < cumulative {
                        inversions = k;
                        break;
                    }
                }
                ranking.insert(inversions, center[stage].clone());
            }
            ranking
        })
        .collect())
}
