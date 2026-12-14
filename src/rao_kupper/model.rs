use crate::constants::{
    DEFAULT_MAX_ITER, DEFAULT_TOL, EPS, FINITE_COEFFICIENTS, MAX_ABILITY, MAX_ITER_ERROR,
    MAX_LOG_TIE, MISSING_COMPARISONS, OUTCOME_RANGE, OUTCOME_WEIGHTS_LENGTH, PAIR_COLUMN,
    PAIR_LENGTH, PLAYER_PREFIX, RIDGE, SELF_COMPARISON, TOL_ERROR, WEIGHTS_RANGE, min_items_error,
};
use crate::linalg::solve;
use crate::numeric::{logistic, standard_errors};
use crate::ranking::validate_unique;

const MIN_LOG_TIE: f64 = 1e-8;
const RAO_KUPPER_TIE_PARAMETER_RANGE: &str = "tie parameter must be finite and at least 1";

type Probabilities = (Vec<f64>, Vec<f64>, Vec<f64>);
type FitParameters = (Vec<f64>, f64, Vec<f64>, f64, bool);

#[derive(Clone, Debug)]
pub struct RaoKupperDesign {
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub outcome: Vec<i32>,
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
pub struct RaoKupperFit {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub std_errors: Vec<f64>,
    pub tie_parameter: f64,
    pub tie_parameter_se: f64,
    pub levels: Vec<String>,
    pub log_likelihood: f64,
    pub converged: bool,
}

fn validate_coefficients(coefficients: &[f64]) -> Result<(), String> {
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(FINITE_COEFFICIENTS.to_string());
    }
    Ok(())
}

fn validate_tie(tie_parameter: f64) -> Result<(), String> {
    if !tie_parameter.is_finite() || tie_parameter < 1.0 {
        return Err(RAO_KUPPER_TIE_PARAMETER_RANGE.to_string());
    }
    Ok(())
}

fn validate_response(outcome: &[i32], weights: &[f64], n: usize) -> Result<(), String> {
    if outcome.len() != n || weights.len() != n {
        return Err(OUTCOME_WEIGHTS_LENGTH.to_string());
    }
    if outcome.iter().any(|value| !(-1..=1).contains(value)) {
        return Err(OUTCOME_RANGE.to_string());
    }
    if weights
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(WEIGHTS_RANGE.to_string());
    }
    Ok(())
}

fn ability(beta: &[f64], index: usize, p: usize) -> f64 {
    if index < p { beta[index] } else { 0.0 }
}

/// Rao-Kupper probabilities for a pair, ordered as first, tie, second.
///
/// `delta = ln(theta)` is the log tie parameter. The tie probability uses
/// `1 - exp(-2 delta)` so that it stays accurate as `theta` approaches one.
fn probabilities(difference: f64, delta: f64) -> (f64, f64, f64) {
    let lower = logistic(difference - delta);
    let upper = logistic(difference + delta);
    let tie = upper * (1.0 - lower) * (-(-2.0 * delta).exp_m1());
    (lower, tie, 1.0 - upper)
}

/// Add the information and score contributions of one comparison.
///
/// With `d = a - b` and `delta = ln(theta)`, the category probabilities are
/// `first = sigma(d - delta)`, `second = sigma(-d - delta)`, and
/// `tie = sigma(d + delta) - sigma(d - delta)`.
fn information_and_gradient(
    design: &RaoKupperDesign,
    beta: &[f64],
    delta: f64,
    p: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let q = p + 1;
    let mut information = vec![vec![0.0; q]; q];
    let mut gradient = vec![0.0; q];

    for (((&left, &right), &outcome), &weight) in design
        .left
        .iter()
        .zip(&design.right)
        .zip(&design.outcome)
        .zip(&design.weights)
    {
        let difference = ability(beta, left, p) - ability(beta, right, p);
        let lower = logistic(difference - delta);
        let upper = logistic(difference + delta);
        let first = lower;
        let second = 1.0 - upper;
        let tie = upper * (1.0 - first) * (-(-2.0 * delta).exp_m1());
        let first_derivative = first * (1.0 - first);
        let second_derivative = upper * (1.0 - upper);

        let (score_difference, score_delta) = match outcome {
            1 => (1.0 - first, -(1.0 - first)),
            0 => (
                (second_derivative - first_derivative) / tie.max(EPS),
                (second_derivative + first_derivative) / tie.max(EPS),
            ),
            _ => (-upper, -upper),
        };

        let first_probability = first.max(EPS);
        let second_probability = second.max(EPS);
        let tie_probability = tie.max(EPS);
        let information_difference = first_derivative * first_derivative / first_probability
            + second_derivative * second_derivative / second_probability
            + (second_derivative - first_derivative) * (second_derivative - first_derivative)
                / tie_probability;
        let information_mixed = -first_derivative * first_derivative / first_probability
            + second_derivative * second_derivative / second_probability
            + (second_derivative - first_derivative) * (second_derivative + first_derivative)
                / tie_probability;
        let information_tie = first_derivative * first_derivative / first_probability
            + second_derivative * second_derivative / second_probability
            + (second_derivative + first_derivative) * (second_derivative + first_derivative)
                / tie_probability;

        if left < p {
            gradient[left] += weight * score_difference;
            information[left][left] += weight * information_difference;
            information[left][p] += weight * information_mixed;
            information[p][left] += weight * information_mixed;
        }
        if right < p {
            gradient[right] -= weight * score_difference;
            information[right][right] += weight * information_difference;
            information[right][p] -= weight * information_mixed;
            information[p][right] -= weight * information_mixed;
        }
        if left < p && right < p {
            information[left][right] -= weight * information_difference;
            information[right][left] -= weight * information_difference;
        }
        gradient[p] += weight * score_delta;
        information[p][p] += weight * information_tie;
    }

    (information, gradient)
}

fn log_prob_terms(design: &RaoKupperDesign, beta: &[f64], delta: f64, p: usize) -> Vec<f64> {
    design
        .left
        .iter()
        .zip(&design.right)
        .zip(&design.outcome)
        .zip(&design.weights)
        .map(|(((&left, &right), &outcome), &weight)| {
            let difference = ability(beta, left, p) - ability(beta, right, p);
            let (first, tie, second) = probabilities(difference, delta);
            let probability = match outcome {
                1 => first,
                0 => tie,
                _ => second,
            };
            weight * probability.max(EPS).ln()
        })
        .collect()
}

fn fit_parameters(
    design: &RaoKupperDesign,
    p: usize,
    tol: f64,
    max_iter: usize,
) -> Result<FitParameters, String> {
    let mut beta = vec![0.0; p];
    let mut delta = std::f64::consts::LN_2;
    let mut converged = false;

    for _ in 0..max_iter {
        let (information, gradient) = information_and_gradient(design, &beta, delta, p);
        let step = solve(information, &gradient, RIDGE)?;
        let mut change = 0.0_f64;
        for (index, coefficient) in beta.iter_mut().enumerate() {
            let next = (*coefficient + step[index]).clamp(-MAX_ABILITY, MAX_ABILITY);
            change = change.max((next - *coefficient).abs());
            *coefficient = next;
        }
        let next_delta = (delta + step[p]).clamp(MIN_LOG_TIE, MAX_LOG_TIE);
        change = change.max((next_delta - delta).abs());
        delta = next_delta;
        if change < tol {
            converged = true;
            break;
        }
    }

    let (information, _) = information_and_gradient(design, &beta, delta, p);
    let errors = standard_errors(&information, RIDGE);
    let std_errors = errors[..p].to_vec();
    let tie_parameter_se = errors[p] * delta.exp();
    Ok((beta, delta, std_errors, tie_parameter_se, converged))
}

fn validate(design: &RaoKupperDesign) -> Result<(), String> {
    let n = design.outcome.len();
    if n == 0 {
        return Err(MISSING_COMPARISONS.to_string());
    }
    if design.levels.len() < 2 {
        return Err(min_items_error("Rao-Kupper"));
    }
    validate_unique(&design.levels)?;
    let p = design.levels.len() - 1;
    validate_response(&design.outcome, &design.weights, n)?;
    if design.left.len() != n || design.right.len() != n {
        return Err(OUTCOME_WEIGHTS_LENGTH.to_string());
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

pub fn fit(design: &RaoKupperDesign, options: &FitOptions) -> Result<RaoKupperFit, String> {
    validate(design)?;
    if !options.tol.is_finite() || options.tol <= 0.0 {
        return Err(TOL_ERROR.to_string());
    }
    if options.max_iter == 0 {
        return Err(MAX_ITER_ERROR.to_string());
    }

    let p = design.levels.len() - 1;
    let (coefficients, delta, std_errors, tie_parameter_se, converged) =
        fit_parameters(design, p, options.tol, options.max_iter)?;
    let tie_parameter = delta.exp();
    let log_likelihood = log_prob_terms(design, &coefficients, delta, p)
        .into_iter()
        .sum();
    let coef_names = design
        .levels
        .iter()
        .take(p)
        .map(|level| format!("{PLAYER_PREFIX}{level}"))
        .collect();

    Ok(RaoKupperFit {
        coefficients,
        coef_names,
        std_errors,
        tie_parameter,
        tie_parameter_se,
        levels: design.levels.clone(),
        log_likelihood,
        converged,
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

pub fn predict(
    coefficients: &[f64],
    tie_parameter: f64,
    left: &[usize],
    right: &[usize],
) -> Result<Probabilities, String> {
    validate_pairs(coefficients, left, right)?;
    validate_tie(tie_parameter)?;
    let p = coefficients.len();
    let delta = tie_parameter.ln();
    let mut first = Vec::with_capacity(left.len());
    let mut tie = Vec::with_capacity(left.len());
    let mut second = Vec::with_capacity(left.len());
    for (&left, &right) in left.iter().zip(right) {
        let (p_first, p_tie, p_second) = probabilities(
            ability(coefficients, left, p) - ability(coefficients, right, p),
            delta,
        );
        first.push(p_first);
        tie.push(p_tie);
        second.push(p_second);
    }
    Ok((first, tie, second))
}

pub fn log_prob(
    coefficients: &[f64],
    tie_parameter: f64,
    left: &[usize],
    right: &[usize],
    outcome: &[i32],
    weights: &[f64],
) -> Result<Vec<f64>, String> {
    validate_pairs(coefficients, left, right)?;
    validate_tie(tie_parameter)?;
    validate_response(outcome, weights, left.len())?;
    let p = coefficients.len();
    let delta = tie_parameter.ln();
    Ok(left
        .iter()
        .zip(right)
        .zip(outcome)
        .zip(weights)
        .map(|(((&left, &right), &outcome), &weight)| {
            let (p_first, p_tie, p_second) = probabilities(
                ability(coefficients, left, p) - ability(coefficients, right, p),
                delta,
            );
            let probability = match outcome {
                1 => p_first,
                0 => p_tie,
                _ => p_second,
            };
            weight * probability.max(EPS).ln()
        })
        .collect())
}
