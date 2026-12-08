use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::babington_smith::model::validate_probabilities;
use crate::constants::{MATCH_MATRIX_ITEMS, MAX_EXACT_ITEMS};
use crate::numeric::logsumexp;
use crate::ranking::validate_unique;

const MCMC_BURN_IN_FACTOR: usize = 20;
const MCMC_THIN_FACTOR: usize = 2;

fn pick(logits: &[f64], items: &[usize], rng: &mut StdRng) -> usize {
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = logits.iter().map(|value| (value - maximum).exp()).sum();
    let mut target = rng.random::<f64>() * total;
    for (index, &logit) in logits.iter().enumerate() {
        target -= (logit - maximum).exp();
        if target < 0.0 {
            return items[index];
        }
    }
    *items.last().expect("logits must not be empty")
}

struct ExactSampler {
    m: usize,
    full: usize,
    log_p: Vec<Vec<f64>>,
    cross: Vec<f64>,
    log_ordering: Vec<f64>,
}

impl ExactSampler {
    fn new(probabilities: &[Vec<f64>]) -> Self {
        let m = probabilities.len();
        let states = 1_usize << m;
        let log_p: Vec<Vec<f64>> = probabilities
            .iter()
            .map(|row| row.iter().map(|value| value.ln()).collect())
            .collect();
        let totals: Vec<f64> = (0..m)
            .map(|first| {
                (0..m)
                    .filter(|&second| second != first)
                    .map(|second| log_p[first][second])
                    .sum()
            })
            .collect();

        // log_sum[mask, item] = sum of log p[item][t] for t in mask, t != item.
        // The diagonal is meaningless and stays out of every accumulation.
        let mut log_sum = vec![0.0; states * m];
        for mask in 1..states {
            let last = mask.trailing_zeros() as usize;
            let previous = mask ^ (1_usize << last);
            for item in 0..m {
                let contribution = if item == last { 0.0 } else { log_p[item][last] };
                log_sum[mask * m + item] = log_sum[previous * m + item] + contribution;
            }
        }

        // log_ordering[mask] = total log weight of every ordering of `mask`.
        let mut log_ordering = vec![0.0; states];
        let mut terms = Vec::with_capacity(m);
        for mask in 1..states {
            terms.clear();
            let mut remaining = mask;
            while remaining != 0 {
                let item = remaining.trailing_zeros() as usize;
                let previous = mask ^ (1_usize << item);
                terms.push(log_ordering[previous] + log_sum[previous * m + item]);
                remaining &= remaining - 1;
            }
            log_ordering[mask] = logsumexp(&terms);
        }

        // cross[mask] = log weight of every top-vs-bottom pair when `mask`
        // is the set of items placed at the top.
        let full = states - 1;
        let mut cross = vec![0.0; states];
        for mask in 0..states {
            let mut remaining = mask;
            while remaining != 0 {
                let item = remaining.trailing_zeros() as usize;
                cross[mask] += totals[item] - log_sum[mask * m + item];
                remaining &= remaining - 1;
            }
        }

        Self {
            m,
            full,
            log_p,
            cross,
            log_ordering,
        }
    }

    fn sample_one(&self, items: &[String], rng: &mut StdRng) -> Vec<String> {
        let mut mask = 0;
        let mut prefix: Vec<usize> = Vec::with_capacity(self.m);
        let mut ranking = Vec::with_capacity(self.m);
        for _ in 0..self.m {
            let mut logits = Vec::with_capacity(self.m);
            let mut candidates = Vec::with_capacity(self.m);
            for item in 0..self.m {
                if mask & (1_usize << item) == 0 {
                    // Weight of the already-chosen prefix beating `item`, so the
                    // conditional is taken on the ordered prefix, not just its set.
                    let added: f64 = prefix
                        .iter()
                        .map(|&earlier| self.log_p[earlier][item])
                        .sum();
                    let next = mask | (1_usize << item);
                    logits.push(added + self.cross[next] + self.log_ordering[self.full ^ next]);
                    candidates.push(item);
                }
            }
            let chosen = pick(&logits, &candidates, rng);
            ranking.push(items[chosen].clone());
            prefix.push(chosen);
            mask |= 1_usize << chosen;
        }
        ranking
    }
}

fn metropolis_step(order: &mut [usize], log_p: &[Vec<f64>], rng: &mut StdRng) {
    let m = order.len();
    if m < 2 {
        return;
    }
    let position = rng.random_range(0..m - 1);
    let first = order[position];
    let second = order[position + 1];
    let delta = log_p[second][first] - log_p[first][second];
    if delta >= 0.0 || rng.random::<f64>().ln() < delta {
        order.swap(position, position + 1);
    }
}

fn mcmc_samples(
    probabilities: &[Vec<f64>],
    items: &[String],
    n_samples: usize,
    rng: &mut StdRng,
) -> Vec<Vec<String>> {
    let m = items.len();
    let log_p: Vec<Vec<f64>> = probabilities
        .iter()
        .map(|row| row.iter().map(|value| value.ln()).collect())
        .collect();
    let mut order: Vec<usize> = (0..m).collect();
    for position in (1..m).rev() {
        let swap = rng.random_range(0..=position);
        order.swap(position, swap);
    }
    for _ in 0..MCMC_BURN_IN_FACTOR * m {
        metropolis_step(&mut order, &log_p, rng);
    }

    let mut rankings = Vec::with_capacity(n_samples);
    for _ in 0..n_samples {
        for _ in 0..MCMC_THIN_FACTOR * m {
            metropolis_step(&mut order, &log_p, rng);
        }
        rankings.push(order.iter().map(|&item| items[item].clone()).collect());
    }
    rankings
}

/// Draw rankings from the normalized Babington-Smith distribution.
/// Small problems use exact subset DP; larger ones use adjacent-swap MCMC.
pub fn sample(
    probabilities: &[Vec<f64>],
    items: &[String],
    n_samples: usize,
    seed: u64,
) -> Result<Vec<Vec<String>>, String> {
    validate_probabilities(probabilities)?;
    if probabilities.len() != items.len() {
        return Err(MATCH_MATRIX_ITEMS.to_string());
    }
    validate_unique(items)?;
    let mut rng = StdRng::seed_from_u64(seed);
    if items.len() <= MAX_EXACT_ITEMS {
        let exact = ExactSampler::new(probabilities);
        Ok((0..n_samples)
            .map(|_| exact.sample_one(items, &mut rng))
            .collect())
    } else {
        Ok(mcmc_samples(probabilities, items, n_samples, &mut rng))
    }
}
