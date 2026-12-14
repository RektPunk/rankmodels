use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::constants::{FINITE_ABILITIES, MATCH_ABILITY_LEVELS, MIN_ITEMS, MIN_ITEMS_ERROR};
use crate::ranking::validate_unique;

/// Standard normal draw by the Box-Muller transform.
fn standard_normal(rng: &mut StdRng) -> f64 {
    let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
    let angle = std::f64::consts::TAU * rng.random::<f64>();
    radius * angle.cos()
}

fn sample_one(abilities: &[f64], levels: &[String], rng: &mut StdRng) -> Vec<String> {
    // `predict` uses `Phi(ability_i - ability_j)`, so the latent utilities need
    // difference variance one: each item gets `ability + N(0, 1 / 2)`.
    let mut utilities: Vec<(f64, &String)> = levels
        .iter()
        .zip(abilities)
        .map(|(level, &ability)| {
            (
                ability + std::f64::consts::FRAC_1_SQRT_2 * standard_normal(rng),
                level,
            )
        })
        .collect();
    utilities.sort_by(|left, right| right.0.total_cmp(&left.0));
    utilities
        .into_iter()
        .map(|(_, level)| level.clone())
        .collect()
}

/// Draw complete rankings whose pairwise probabilities follow the fitted abilities.
pub fn sample(
    abilities: &[f64],
    levels: &[String],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    if levels.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    if abilities.len() != levels.len() {
        return Err(MATCH_ABILITY_LEVELS.to_string());
    }
    if abilities.iter().any(|value| !value.is_finite()) {
        return Err(FINITE_ABILITIES.to_string());
    }

    validate_unique(levels)?;

    let mut rng = StdRng::seed_from_u64(seed);
    Ok((0..n_samples)
        .map(|_| sample_one(abilities, levels, &mut rng))
        .collect())
}
