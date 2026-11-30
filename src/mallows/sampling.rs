use std::collections::HashSet;

use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::mallows::common::MIN_ITEMS;

struct Fenwick {
    tree: Vec<usize>,
    n: usize,
}

impl Fenwick {
    fn new(n: usize) -> Self {
        let mut tree = vec![0; n + 1];
        for index in 1..=n {
            tree[index] += 1;
            let parent = index + index.isolate_lowest_one();
            if parent <= n {
                tree[parent] += tree[index];
            }
        }
        Self { tree, n }
    }

    fn take_kth(&mut self, mut k: usize) -> usize {
        let mut index = 0;
        let mut step = 1;
        while step <= self.n / 2 {
            step *= 2;
        }

        while step != 0 {
            let next = index + step;
            if next <= self.n && self.tree[next] < k {
                index = next;
                k -= self.tree[next];
            }
            step >>= 1;
        }

        let position = index + 1;
        let mut cursor = position;
        while cursor <= self.n {
            self.tree[cursor] -= 1;
            cursor += cursor.isolate_lowest_one();
        }
        position - 1
    }
}

fn truncated_geometric<R: RngExt + ?Sized>(phi: f64, max_r: usize, rng: &mut R) -> usize {
    if max_r == 0 || phi == 0.0 {
        return 0;
    }
    if phi == 1.0 {
        return rng.random_range(0..=max_r);
    }

    let log_phi = phi.ln();
    let denominator = -((max_r as f64 + 1.0) * log_phi).exp_m1();
    let target = rng.random::<f64>() * denominator;

    let mut low = 0;
    let mut high = max_r;
    while low < high {
        let middle = low + (high - low) / 2;
        let cumulative = -((middle as f64 + 1.0) * log_phi).exp_m1();
        if cumulative > target {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    low
}

fn sample_one<R: RngExt + ?Sized>(center: &[String], phi: f64, rng: &mut R) -> Vec<String> {
    let mut remaining = Fenwick::new(center.len());
    let mut ranking = Vec::with_capacity(center.len());

    for index in 0..center.len() {
        let inversions = truncated_geometric(phi, center.len() - index - 1, rng);
        let selected = remaining.take_kth(inversions + 1);
        ranking.push(center[selected].clone());
    }

    ranking
}

pub fn sample(
    center: &[String],
    phi: f64,
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    if center.len() < MIN_ITEMS {
        return Err("center must contain at least two items".to_string());
    }
    if !phi.is_finite() || !(0.0..=1.0).contains(&phi) {
        return Err("phi must be between 0 and 1".to_string());
    }

    let mut seen = HashSet::new();
    if center.iter().any(|item| !seen.insert(item.as_str())) {
        return Err("center must contain unique items".to_string());
    }

    let mut rng = StdRng::seed_from_u64(seed);
    Ok((0..n_samples)
        .map(|_| sample_one(center, phi, &mut rng))
        .collect())
}
