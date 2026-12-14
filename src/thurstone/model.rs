use crate::constants::{
    COEFFICIENT_REQUIRED, DEFAULT_MAX_ITER, DEFAULT_TOL, EPS, FINITE_COEFFICIENTS, MAX_ABILITY,
    MAX_ITER_ERROR, MISSING_COMPARISONS, PAIR_COLUMN, PAIR_LENGTH, PLAYER_PREFIX, RIDGE,
    SELF_COMPARISON, TOL_ERROR, WEIGHTS_RANGE, Y_RANGE, Y_WEIGHTS_LENGTH, min_items_error,
};
use crate::linalg::solve;
use crate::numeric::{normal_cdf, normal_logcdf, normal_logpdf, standard_errors};
use crate::ranking::validate_unique;

#[derive(Clone, Debug)]
pub struct ThurstoneDesign {
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub y: Vec<f64>,
    pub weights: Vec<f64>,
    pub levels: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            tol: DEFAULT_TOL,
            max_iter: DEFAULT_MAX_ITER,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ThurstoneFit {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub std_errors: Vec<f64>,
    pub levels: Vec<String>,
    pub log_likelihood: f64,
    pub converged: bool,
}

#[derive(Clone, Debug)]
struct GlmFit {
    coefficients: Vec<f64>,
    std_errors: Vec<f64>,
    converged: bool,
}

fn ability(beta: &[f64], index: usize) -> f64 {
    if index < beta.len() { beta[index] } else { 0.0 }
}

fn validate_coefficients(coefficients: &[f64]) -> Result<(), String> {
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(FINITE_COEFFICIENTS.to_string());
    }
    Ok(())
}

fn validate_response(y: &[f64], weights: &[f64], n: usize) -> Result<(), String> {
    if y.len() != n || weights.len() != n {
        return Err(Y_WEIGHTS_LENGTH.to_string());
    }
    if y.iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(Y_RANGE.to_string());
    }
    if weights
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(WEIGHTS_RANGE.to_string());
    }
    Ok(())
}

fn weighted_log_prob(
    left: &[usize],
    right: &[usize],
    y: &[f64],
    weights: &[f64],
    beta: &[f64],
) -> Vec<f64> {
    left.iter()
        .zip(right)
        .zip(y)
        .zip(weights)
        .map(|(((&left, &right), &y), &weight)| {
            let eta = ability(beta, left) - ability(beta, right);
            weight * (y * normal_logcdf(eta) + (1.0 - y) * normal_logcdf(-eta))
        })
        .collect()
}

/// Accumulate the Fisher information and score of one probit comparison.
///
/// With `eta = a - b`, the score is
/// `phi(eta) * (y - Phi(eta)) / (Phi(eta) * Phi(-eta))` and the expected
/// information is `phi(eta)^2 / (Phi(eta) * Phi(-eta))`.
fn information_and_gradient(
    design: &ThurstoneDesign,
    beta: &[f64],
    p: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut information = vec![vec![0.0; p]; p];
    let mut gradient = vec![0.0; p];

    for (((&left, &right), &y), &weight) in design
        .left
        .iter()
        .zip(&design.right)
        .zip(&design.y)
        .zip(&design.weights)
    {
        let eta = ability(beta, left) - ability(beta, right);
        let log_first = normal_logcdf(eta);
        let log_second = normal_logcdf(-eta);
        let log_density = normal_logpdf(eta);
        let first_ratio = (log_density - log_first).exp();
        let second_ratio = (log_density - log_second).exp();
        let score = weight * (y * first_ratio - (1.0 - y) * second_ratio);
        let information_weight = weight * (first_ratio * second_ratio);

        if left < p {
            gradient[left] += score;
            information[left][left] += information_weight;
        }
        if right < p {
            gradient[right] -= score;
            information[right][right] += information_weight;
        }
        if left < p && right < p {
            information[left][right] -= information_weight;
            information[right][left] -= information_weight;
        }
    }

    (information, gradient)
}

/// Fit probit abilities by Fisher scoring.
fn fit_parameters(
    design: &ThurstoneDesign,
    p: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GlmFit, String> {
    let n = design.y.len();
    if n == 0 {
        return Err(MISSING_COMPARISONS.to_string());
    }
    if p == 0 {
        return Err(COEFFICIENT_REQUIRED.to_string());
    }
    if design.left.len() != n || design.right.len() != n {
        return Err(Y_WEIGHTS_LENGTH.to_string());
    }
    if design
        .left
        .iter()
        .chain(&design.right)
        .any(|&column| column > p)
    {
        return Err(PAIR_COLUMN.to_string());
    }
    if design
        .left
        .iter()
        .zip(&design.right)
        .any(|(&left, &right)| left == right)
    {
        return Err(SELF_COMPARISON.to_string());
    }
    validate_response(&design.y, &design.weights, n)?;
    if !tol.is_finite() || tol <= 0.0 {
        return Err(TOL_ERROR.to_string());
    }
    if max_iter == 0 {
        return Err(MAX_ITER_ERROR.to_string());
    }

    let mut beta = vec![0.0; p];
    let mut converged = false;

    for _ in 0..max_iter {
        let (information, gradient) = information_and_gradient(design, &beta, p);
        let step = solve(information, &gradient, RIDGE)?;
        let mut delta = 0.0_f64;
        for (coefficient, increment) in beta.iter_mut().zip(step) {
            let next = (*coefficient + increment).clamp(-MAX_ABILITY, MAX_ABILITY);
            delta = delta.max((next - *coefficient).abs());
            *coefficient = next;
        }
        if delta < tol {
            converged = true;
            break;
        }
    }

    let (information, _) = information_and_gradient(design, &beta, p);
    let std_errors = standard_errors(&information, RIDGE);

    Ok(GlmFit {
        coefficients: beta,
        std_errors,
        converged,
    })
}

fn validate(design: &ThurstoneDesign) -> Result<(), String> {
    let n = design.y.len();
    if n == 0 {
        return Err(MISSING_COMPARISONS.to_string());
    }
    if design.levels.len() < 2 {
        return Err(min_items_error("Thurstone"));
    }
    validate_unique(&design.levels)?;
    if design.left.len() != n || design.right.len() != n || design.weights.len() != n {
        return Err(Y_WEIGHTS_LENGTH.to_string());
    }
    validate_response(&design.y, &design.weights, n)
}

pub fn fit(design: &ThurstoneDesign, options: &FitOptions) -> Result<ThurstoneFit, String> {
    validate(design)?;
    let p = design.levels.len() - 1;
    let fit = fit_parameters(design, p, options.tol, options.max_iter)?;
    let log_likelihood = weighted_log_prob(
        &design.left,
        &design.right,
        &design.y,
        &design.weights,
        &fit.coefficients,
    )
    .into_iter()
    .sum();
    let coef_names = design
        .levels
        .iter()
        .take(p)
        .map(|level| format!("{PLAYER_PREFIX}{level}"))
        .collect();

    Ok(ThurstoneFit {
        coefficients: fit.coefficients,
        coef_names,
        std_errors: fit.std_errors,
        levels: design.levels.clone(),
        log_likelihood,
        converged: fit.converged,
    })
}

fn validate_pairs(coefficients: &[f64], left: &[usize], right: &[usize]) -> Result<(), String> {
    validate_coefficients(coefficients)?;
    if left.is_empty() {
        return Err(MISSING_COMPARISONS.to_string());
    }
    if left.len() != right.len() {
        return Err(PAIR_LENGTH.to_string());
    }
    let p = coefficients.len();
    if left.iter().chain(right).any(|&column| column > p) {
        return Err(PAIR_COLUMN.to_string());
    }
    if left.iter().zip(right).any(|(&left, &right)| left == right) {
        return Err(SELF_COMPARISON.to_string());
    }
    Ok(())
}

pub fn predict(coefficients: &[f64], left: &[usize], right: &[usize]) -> Result<Vec<f64>, String> {
    validate_pairs(coefficients, left, right)?;
    Ok(left
        .iter()
        .zip(right)
        .map(|(&left, &right)| {
            normal_cdf(ability(coefficients, left) - ability(coefficients, right))
                .clamp(EPS, 1.0 - EPS)
        })
        .collect())
}

pub fn log_prob(
    coefficients: &[f64],
    left: &[usize],
    right: &[usize],
    y: &[f64],
    weights: &[f64],
) -> Result<Vec<f64>, String> {
    validate_pairs(coefficients, left, right)?;
    validate_response(y, weights, left.len())?;
    Ok(weighted_log_prob(left, right, y, weights, coefficients))
}
