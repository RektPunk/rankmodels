use crate::babington_smith::sampling::sample as sample_product;
use crate::constants::{MIN_ITEMS, MIN_ITEMS_ERROR};

/// Draw complete rankings from the normalized product of the fitted pairwise probabilities.
/// This is the Mallows-Bradley-Terry distribution because the pairwise probabilities come from a common set of item abilities.
pub fn sample(
    probabilities: &[Vec<f64>],
    items: &[String],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    if items.len() < MIN_ITEMS {
        return Err(MIN_ITEMS_ERROR.to_string());
    }
    sample_product(probabilities, items, n_samples, seed)
}
