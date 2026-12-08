use crate::constants::{
    COEFFICIENT_REQUIRED, DEFAULT_MAX_ITER, DEFAULT_TOL, EPS, FINITE_COEFFICIENTS, MAX_ITER_ERROR,
    MISSING_COMPARISONS, PAIR_COLUMN, PAIR_LENGTH, PLAYER_PREFIX, RIDGE, SELF_COMPARISON,
    TOL_ERROR, WEIGHTS_RANGE, Y_RANGE, Y_WEIGHTS_LENGTH, min_items_error,
};
use crate::linalg::solve;
use crate::numeric::{logistic, standard_errors};
use crate::ranking::validate_unique;

const DERIVATIVE_FLOOR: f64 = 1e-10;
const DESIGN_RESPONSE_LENGTH: &str = "design and response must have the same number of rows";

#[derive(Clone, Debug)]
pub struct BtDesign {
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
pub struct BradleyTerryFit {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub std_errors: Vec<f64>,
    pub levels: Vec<String>,
    pub log_likelihood: f64,
    pub converged: bool,
}

#[derive(Clone, Debug)]
struct Response {
    y: Vec<f64>,
    weights: Vec<f64>,
}

#[derive(Clone, Debug)]
struct PairDesign {
    left: Vec<usize>,
    right: Vec<usize>,
}

#[derive(Clone, Debug)]
struct GlmFit {
    coefficients: Vec<f64>,
    std_errors: Vec<f64>,
    converged: bool,
}

/// Linear predictor for one pair. `column == beta.len()` denotes the baseline.
fn eta(left: usize, right: usize, beta: &[f64]) -> f64 {
    let p = beta.len();
    let first = if left < p { beta[left] } else { 0.0 };
    let second = if right < p { beta[right] } else { 0.0 };
    first - second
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
            let mu = logistic(eta(left, right, beta)).clamp(EPS, 1.0 - EPS);
            weight * (y * mu.ln() + (1.0 - y) * (1.0 - mu).ln())
        })
        .collect()
}

/// Accumulate the information matrix and score in O(n) using two columns per row.
fn information_and_rhs(
    pairs: &PairDesign,
    response: &Response,
    beta: &[f64],
    p: usize,
    working_weights: &mut [f64],
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut information = vec![vec![0.0; p]; p];
    let mut rhs = vec![0.0; p];
    for ((((&left, &right), &y), &weight), slot) in pairs
        .left
        .iter()
        .zip(&pairs.right)
        .zip(&response.y)
        .zip(&response.weights)
        .zip(working_weights.iter_mut())
    {
        let eta_i = eta(left, right, beta);
        let mu = logistic(eta_i).clamp(EPS, 1.0 - EPS);
        let derivative = (mu * (1.0 - mu)).max(DERIVATIVE_FLOOR);
        let working = eta_i + (y - mu) / derivative;
        let weight = weight * derivative;
        *slot = weight;

        if left < p {
            information[left][left] += weight;
            rhs[left] += weight * working;
        }
        if right < p {
            information[right][right] += weight;
            rhs[right] -= weight * working;
        }
        if left < p && right < p {
            information[left][right] -= weight;
            information[right][left] -= weight;
        }
    }
    (information, rhs)
}

/// Fit binomial Bradley-Terry abilities by iteratively reweighted least squares.
fn fit_glm(
    pairs: &PairDesign,
    response: &Response,
    p: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GlmFit, String> {
    let n = response.y.len();
    if n == 0 {
        return Err(MISSING_COMPARISONS.to_string());
    }
    if p == 0 {
        return Err(COEFFICIENT_REQUIRED.to_string());
    }
    if pairs.left.len() != n || pairs.right.len() != n {
        return Err(DESIGN_RESPONSE_LENGTH.to_string());
    }
    if pairs
        .left
        .iter()
        .chain(&pairs.right)
        .any(|&column| column > p)
    {
        return Err(PAIR_COLUMN.to_string());
    }
    if pairs
        .left
        .iter()
        .zip(&pairs.right)
        .any(|(&left, &right)| left == right)
    {
        return Err(SELF_COMPARISON.to_string());
    }
    validate_response(&response.y, &response.weights, n)?;
    if !tol.is_finite() || tol <= 0.0 {
        return Err(TOL_ERROR.to_string());
    }
    if max_iter == 0 {
        return Err(MAX_ITER_ERROR.to_string());
    }

    let mut beta = vec![0.0; p];
    let mut converged = false;
    let mut working_weights = vec![0.0; n];

    for _ in 0..max_iter {
        let (information, rhs) =
            information_and_rhs(pairs, response, &beta, p, &mut working_weights);
        let next = solve(information, &rhs, RIDGE)?;
        let delta = next
            .iter()
            .zip(&beta)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        beta = next;
        if delta < tol {
            converged = true;
            break;
        }
    }

    let (information, _) = information_and_rhs(pairs, response, &beta, p, &mut working_weights);
    let std_errors = standard_errors(&information, RIDGE);

    Ok(GlmFit {
        coefficients: beta,
        std_errors,
        converged,
    })
}

fn validate(design: &BtDesign) -> Result<(), String> {
    let n = design.y.len();
    if n == 0 {
        return Err(MISSING_COMPARISONS.to_string());
    }
    if design.levels.len() < 2 {
        return Err(min_items_error("Bradley-Terry"));
    }
    validate_unique(&design.levels)?;
    let p = design.levels.len() - 1;
    if design.left.len() != n || design.right.len() != n || design.weights.len() != n {
        return Err(DESIGN_RESPONSE_LENGTH.to_string());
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
    Ok(())
}

pub fn fit(design: &BtDesign, options: &FitOptions) -> Result<BradleyTerryFit, String> {
    validate(design)?;
    let p = design.levels.len() - 1;
    let pairs = PairDesign {
        left: design.left.clone(),
        right: design.right.clone(),
    };
    let response = Response {
        y: design.y.clone(),
        weights: design.weights.clone(),
    };
    let fit = fit_glm(&pairs, &response, p, options.tol, options.max_iter)?;
    let terms = weighted_log_prob(
        &pairs.left,
        &pairs.right,
        &response.y,
        &response.weights,
        &fit.coefficients,
    );
    let log_likelihood = terms.into_iter().sum();
    let coef_names = design
        .levels
        .iter()
        .take(p)
        .map(|level| format!("{PLAYER_PREFIX}{level}"))
        .collect();

    Ok(BradleyTerryFit {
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
        .map(|(&left, &right)| logistic(eta(left, right, coefficients)).clamp(EPS, 1.0 - EPS))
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
