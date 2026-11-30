use crate::constants::{
    COEFFICIENT_LENGTH, EPS, FINITE_COEFFICIENTS, ITEM_PREFIX, MAX_ABILITY, MAX_ITER_ERROR,
    MIN_ITEMS, PAIR_COLUMN, PAIR_LENGTH, RIDGE, TOL_ERROR, min_items_error,
};
use crate::linalg::solve;
use crate::numeric::{logistic, standard_errors};
use crate::ranking::{encode_against, encode_rankings, validate_unique};

#[derive(Clone, Debug)]
pub struct PlackettLuceFit {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub abilities: Vec<f64>,
    pub std_errors: Vec<f64>,
    pub items: Vec<String>,
    pub log_likelihood: f64,
    pub converged: bool,
}

fn coefficient(beta: &[f64], index: usize) -> f64 {
    beta.get(index)
        .copied()
        .unwrap_or(0.0)
        .clamp(-MAX_ABILITY, MAX_ABILITY)
}

fn weight(beta: &[f64], index: usize) -> f64 {
    coefficient(beta, index).exp()
}

fn information_and_gradient(
    encoded: &[Vec<usize>],
    beta: &[f64],
    p: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut information = vec![vec![0.0; p]; p];
    let mut gradient = vec![0.0; p];
    let weights: Vec<f64> = (0..=p).map(|item| weight(beta, item)).collect();
    let n_items = weights.len();
    let mut inverse_denominators = vec![0.0; n_items];
    let mut cumulative_inverse = vec![0.0; n_items];
    let mut cumulative_inverse_squared = vec![0.0; n_items];

    for ranking in encoded {
        let mut denominator = 0.0;
        for position in (0..ranking.len()).rev() {
            denominator += weights[ranking[position]];
            inverse_denominators[position] = denominator.recip();
        }

        let mut inverse_sum = 0.0;
        let mut inverse_square_sum = 0.0;
        for (position, &item) in ranking.iter().enumerate() {
            let inverse = inverse_denominators[position];
            inverse_sum += inverse;
            inverse_square_sum += inverse * inverse;
            cumulative_inverse[position] = inverse_sum;
            cumulative_inverse_squared[position] = inverse_square_sum;

            if item < p {
                let item_weight = weights[item];
                gradient[item] += 1.0 - item_weight * inverse_sum;
                information[item][item] +=
                    item_weight * inverse_sum - item_weight * item_weight * inverse_square_sum;
            }
        }

        for first_position in 0..ranking.len() {
            let first = ranking[first_position];
            if first >= p {
                continue;
            }
            for &second in ranking.iter().skip(first_position + 1) {
                if second < p {
                    let inverse_square_sum = cumulative_inverse_squared[first_position];
                    let cross = weights[first] * inverse_square_sum * weights[second];
                    information[first][second] -= cross;
                    information[second][first] -= cross;
                }
            }
        }
    }

    (information, gradient)
}

fn log_likelihood(encoded: &[Vec<usize>], beta: &[f64]) -> f64 {
    let mut total = 0.0;
    for ranking in encoded {
        let mut denominator = 0.0;
        for position in (0..ranking.len()).rev() {
            let item = ranking[position];
            denominator += weight(beta, item);
            total += coefficient(beta, item) - denominator.max(EPS).ln();
        }
    }
    total
}

pub fn fit(rankings: &[Vec<String>], tol: f64, max_iter: usize) -> Result<PlackettLuceFit, String> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(TOL_ERROR.to_string());
    }
    if max_iter == 0 {
        return Err(MAX_ITER_ERROR.to_string());
    }
    let (items, encoded) = encode_rankings(rankings, "Plackett-Luce")?;
    let p = items.len() - 1;
    let mut beta = vec![0.0; p];
    let mut converged = false;

    for _ in 0..max_iter {
        let (information, gradient) = information_and_gradient(&encoded, &beta, p);
        let step = solve(information, &gradient, RIDGE)?;
        let next: Vec<f64> = step
            .iter()
            .enumerate()
            .map(|(index, &change)| {
                (coefficient(&beta, index) + change).clamp(-MAX_ABILITY, MAX_ABILITY)
            })
            .collect();
        let delta = next
            .iter()
            .zip(&beta)
            .map(|(&new, &old)| (new - old).abs())
            .fold(0.0_f64, f64::max);

        beta = next;
        if delta < tol {
            converged = true;
            break;
        }
    }

    let (final_information, _) = information_and_gradient(&encoded, &beta, p);
    let std_errors = standard_errors(&final_information, RIDGE);

    Ok(PlackettLuceFit {
        coefficients: beta.clone(),
        coef_names: items
            .iter()
            .take(p)
            .map(|item| format!("{ITEM_PREFIX}{item}"))
            .collect(),
        abilities: beta.clone(),
        std_errors,
        items,
        log_likelihood: log_likelihood(&encoded, &beta),
        converged,
    })
}

fn validate_coefficients(coefficients: &[f64]) -> Result<(), String> {
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(FINITE_COEFFICIENTS.to_string());
    }
    Ok(())
}

fn validate_fitted(coefficients: &[f64], items: &[String]) -> Result<(), String> {
    if items.len() < MIN_ITEMS {
        return Err(min_items_error("Plackett-Luce"));
    }
    if coefficients.len() + 1 != items.len() {
        return Err(COEFFICIENT_LENGTH.to_string());
    }
    validate_coefficients(coefficients)?;
    validate_unique(items)
}

pub fn log_prob(
    rankings: &[Vec<String>],
    coefficients: &[f64],
    items: &[String],
) -> Result<Vec<f64>, String> {
    validate_fitted(coefficients, items)?;
    let encoded = encode_against(rankings, items)?;
    Ok(encoded
        .iter()
        .map(|ranking| {
            let mut denominator = 0.0;
            let mut total = 0.0;
            for position in (0..ranking.len()).rev() {
                let item = ranking[position];
                denominator += weight(coefficients, item);
                total += coefficient(coefficients, item) - denominator.max(EPS).ln();
            }
            total
        })
        .collect())
}

pub fn pairwise_probability(
    coefficients: &[f64],
    left: &[usize],
    right: &[usize],
) -> Result<Vec<f64>, String> {
    validate_coefficients(coefficients)?;
    if left.len() != right.len() {
        return Err(PAIR_LENGTH.to_string());
    }
    if left
        .iter()
        .chain(right)
        .any(|&index| index > coefficients.len())
    {
        return Err(PAIR_COLUMN.to_string());
    }
    Ok(left
        .iter()
        .zip(right)
        .map(|(&first, &second)| {
            let difference = coefficient(coefficients, first) - coefficient(coefficients, second);
            logistic(difference).clamp(EPS, 1.0 - EPS)
        })
        .collect())
}
