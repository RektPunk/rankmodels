use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::constants::{FINITE_ABILITIES, MATCH_ABILITY_ITEMS, MIN_ITEMS_ERROR};
use crate::ranking::validate_unique;

const MIN_SAMPLING_WEIGHT: f64 = 1e-300;

fn sample_one(abilities: &[f64], items: &[String], rng: &mut StdRng) -> Vec<String> {
    let max_ability = abilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // The earliest independent Exp(rate = exp(ability)) clocks give a Plackett-Luce order.
    let mut clocks: Vec<(f64, &String)> = items
        .iter()
        .zip(abilities)
        .map(|(level, &ability)| {
            let weight = (ability - max_ability).exp().max(MIN_SAMPLING_WEIGHT);
            let clock = -(1.0 - rng.random::<f64>()).ln() / weight;
            (clock, level)
        })
        .collect();
    clocks.sort_by(|left, right| left.0.total_cmp(&right.0));
    clocks.into_iter().map(|(_, level)| level.clone()).collect()
}

/// Draw complete rankings whose pairwise probabilities follow the fitted BT abilities.
pub fn sample(
    items: &[String],
    abilities: &[f64],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    if items.len() < 2 {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    if abilities.len() != items.len() {
        return Err(MATCH_ABILITY_ITEMS.to_string());
    }
    if abilities.iter().any(|value| !value.is_finite()) {
        return Err(FINITE_ABILITIES.to_string());
    }

    validate_unique(items)?;

    let mut rng = StdRng::seed_from_u64(seed);
    Ok((0..n_samples)
        .map(|_| sample_one(abilities, items, &mut rng))
        .collect())
}
