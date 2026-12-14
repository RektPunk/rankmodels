use crate::constants::{MIN_ITEMS, MIN_ITEMS_ERROR};

pub fn sample(
    coefficients: &[f64],
    items: &[String],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    if items.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    let mut abilities = coefficients.to_vec();
    if abilities.len() == items.len().saturating_sub(1) {
        abilities.push(0.0);
    }
    crate::bradley_terry::sampling::sample(&abilities, items, n_samples, seed)
}
