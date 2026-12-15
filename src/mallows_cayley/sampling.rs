use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::constants::{MIN_ITEMS, MIN_ITEMS_ERROR, PHI_RANGE};
use crate::ranking::validate_unique;

fn sample_one<R: RngExt + ?Sized>(center: &[String], phi: f64, rng: &mut R) -> Vec<String> {
    let n_items = center.len();
    let mut cycles: Vec<Vec<usize>> = vec![vec![n_items - 1]];

    for item in (0..n_items - 1).rev() {
        let larger = n_items - 1 - item;
        if phi == 0.0 {
            cycles.push(vec![item]);
            continue;
        }
        let probability = (larger as f64 * phi) / (1.0 + larger as f64 * phi);
        if rng.random::<f64>() >= probability {
            cycles.push(vec![item]);
            continue;
        }

        let chosen = item + 1 + rng.random_range(0..larger);
        let cycle_index = cycles
            .iter()
            .position(|cycle| cycle.contains(&chosen))
            .expect("larger item must belong to a cycle");
        let position = cycles[cycle_index]
            .iter()
            .position(|&value| value == chosen)
            .expect("larger item must belong to a cycle");
        cycles[cycle_index].insert(position, item);
    }

    let mut successors = vec![0_usize; n_items];
    for cycle in &cycles {
        for (position, &item) in cycle.iter().enumerate() {
            successors[item] = cycle[(position + 1) % cycle.len()];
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

    let mut rng = StdRng::seed_from_u64(seed);
    Ok((0..n_samples)
        .map(|_| sample_one(center, phi, &mut rng))
        .collect())
}
