use crate::bradley_terry::glm::{PairDesign, Response, fit as glm_fit, logistic};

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
            tol: 1e-10,
            max_iter: 100,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BtModel {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub std_errors: Vec<f64>,
    pub levels: Vec<String>,
    pub log_likelihood: f64,
    pub converged: bool,
}

/// Linear predictor for one pair. `column == beta.len()` denotes the baseline.
pub(crate) fn eta(left: usize, right: usize, beta: &[f64]) -> f64 {
    let p = beta.len();
    let first = if left < p { beta[left] } else { 0.0 };
    let second = if right < p { beta[right] } else { 0.0 };
    first - second
}

fn validate(design: &BtDesign) -> Result<(), String> {
    let n = design.y.len();
    if n == 0 {
        return Err("at least one comparison is required".to_string());
    }
    if design.levels.len() < 2 {
        return Err("at least two players are required".to_string());
    }
    let p = design.levels.len() - 1;
    if design.left.len() != n || design.right.len() != n || design.weights.len() != n {
        return Err("design and response must have the same number of rows".to_string());
    }
    if design
        .left
        .iter()
        .chain(&design.right)
        .any(|&column| column > p)
    {
        return Err("pair column must be a player or the baseline".to_string());
    }
    if design
        .left
        .iter()
        .zip(&design.right)
        .any(|(&left, &right)| left == right)
    {
        return Err("a player cannot be compared with itself".to_string());
    }
    Ok(())
}

pub fn fit_model(design: &BtDesign, options: &FitOptions) -> Result<BtModel, String> {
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
    let fit = glm_fit(&pairs, &response, p, options.tol, options.max_iter)?;
    let coef_names = design
        .levels
        .iter()
        .take(p)
        .map(|level| format!("player:{level}"))
        .collect();

    Ok(BtModel {
        coefficients: fit.coefficients,
        coef_names,
        std_errors: fit.std_errors,
        levels: design.levels.clone(),
        log_likelihood: -0.5 * fit.deviance,
        converged: fit.converged,
    })
}

fn validate_pairs(coefficients: &[f64], left: &[usize], right: &[usize]) -> Result<(), String> {
    if left.len() != right.len() {
        return Err("pair columns must have the same length".to_string());
    }
    let p = coefficients.len();
    if left.iter().chain(right).any(|&column| column > p) {
        return Err("pair column must be a player or the baseline".to_string());
    }
    Ok(())
}

pub fn predict(coefficients: &[f64], left: &[usize], right: &[usize]) -> Result<Vec<f64>, String> {
    validate_pairs(coefficients, left, right)?;
    Ok(left
        .iter()
        .zip(right)
        .map(|(&left, &right)| logistic(eta(left, right, coefficients)).clamp(1e-12, 1.0 - 1e-12))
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
    if y.len() != left.len() || weights.len() != left.len() {
        return Err("y and weights must match the number of pairs".to_string());
    }
    Ok(left
        .iter()
        .zip(right)
        .zip(y)
        .zip(weights)
        .map(|(((&left, &right), &y), &weight)| {
            let mu = logistic(eta(left, right, coefficients)).clamp(1e-12, 1.0 - 1e-12);
            weight * (y * mu.ln() + (1.0 - y) * (1.0 - mu).ln())
        })
        .collect())
}
