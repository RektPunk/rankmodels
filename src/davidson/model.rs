use crate::constants::{
    DEFAULT_MAX_ITER, DEFAULT_TOL, EPS, FINITE_COEFFICIENTS, MAX_ABILITY, MAX_ITER_ERROR,
    MAX_LOG_TIE, MISSING_COMPARISONS, OUTCOME_RANGE, OUTCOME_WEIGHTS_LENGTH, PAIR_COLUMN,
    PAIR_LENGTH, PLAYER_PREFIX, RIDGE, SELF_COMPARISON, TOL_ERROR, WEIGHTS_RANGE, min_items_error,
};
use crate::linalg::solve;
use crate::numeric::standard_errors;
use crate::ranking::validate_unique;

const TIE_PARAMETER_RANGE: &str = "tie parameter must be positive and finite";

type Probabilities = (Vec<f64>, Vec<f64>, Vec<f64>);
type FitParameters = (Vec<f64>, f64, Vec<f64>, f64, bool);

#[derive(Clone, Debug)]
pub struct DavidsonDesign {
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
pub struct DavidsonFit {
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
    if !tie_parameter.is_finite() || tie_parameter <= 0.0 {
        return Err(TIE_PARAMETER_RANGE.to_string());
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

/// Davidson probabilities for a pair, ordered as first, tie, second.
fn probabilities(first: f64, second: f64, gamma: f64) -> (f64, f64, f64) {
    let eta_first = first;
    let eta_tie = gamma + 0.5 * (first + second);
    let eta_second = second;
    let maximum = eta_first.max(eta_tie).max(eta_second);
    let first_weight = (eta_first - maximum).exp();
    let tie_weight = (eta_tie - maximum).exp();
    let second_weight = (eta_second - maximum).exp();
    let total = first_weight + tie_weight + second_weight;
    (
        first_weight / total,
        tie_weight / total,
        second_weight / total,
    )
}

fn ability(beta: &[f64], index: usize, p: usize) -> f64 {
    if index < p { beta[index] } else { 0.0 }
}

/// Add the information and score contributions of one comparison.
///
/// Each outcome is a multinomial category with linear predictors
/// `first = a`, `tie = gamma + (a + b) / 2`, and `second = b`.
fn information_and_gradient(
    design: &DavidsonDesign,
    beta: &[f64],
    gamma: f64,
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
        let left_ability = ability(beta, left, p);
        let right_ability = ability(beta, right, p);
        let (p_first, p_tie, p_second) = probabilities(left_ability, right_ability, gamma);

        // `support` holds the union of the three category gradients. The third
        // entry of each tuple is the tie coefficient and the last is gamma.
        let mut support = [(0_usize, 0.0, 0.0, 0.0); 3];
        let mut count = 0;
        if left < p {
            support[count] = (left, 1.0, 0.5, 0.0);
            count += 1;
        }
        if right < p {
            support[count] = (right, 0.0, 0.5, 1.0);
            count += 1;
        }
        support[count] = (p, 0.0, 1.0, 0.0);
        count += 1;

        let mut mean = [(0_usize, 0.0); 3];
        for (slot, &(index, x_first, x_tie, x_second)) in
            mean.iter_mut().zip(support.iter()).take(count)
        {
            *slot = (
                index,
                p_first * x_first + p_tie * x_tie + p_second * x_second,
            );
        }

        if left < p {
            information[left][left] += weight * p_first;
        }
        if right < p {
            information[right][right] += weight * p_second;
        }
        for (first_index, _, first_tie, _) in support.iter().take(count).copied() {
            for (second_index, _, second_tie, _) in support.iter().take(count).copied() {
                information[first_index][second_index] += weight * p_tie * first_tie * second_tie;
            }
        }
        for &(first_index, first_mean) in mean.iter().take(count) {
            for &(second_index, second_mean) in mean.iter().take(count) {
                information[first_index][second_index] -= weight * first_mean * second_mean;
            }
        }

        for (&(index, x_first, x_tie, x_second), &(_, mean_value)) in
            support.iter().zip(mean.iter()).take(count)
        {
            let observed = match outcome {
                1 => x_first,
                0 => x_tie,
                _ => x_second,
            };
            gradient[index] += weight * (observed - mean_value);
        }
    }

    (information, gradient)
}

fn log_prob_terms(design: &DavidsonDesign, beta: &[f64], gamma: f64, p: usize) -> Vec<f64> {
    design
        .left
        .iter()
        .zip(&design.right)
        .zip(&design.outcome)
        .zip(&design.weights)
        .map(|(((&left, &right), &outcome), &weight)| {
            let left_ability = ability(beta, left, p);
            let right_ability = ability(beta, right, p);
            let (p_first, p_tie, p_second) = probabilities(left_ability, right_ability, gamma);
            let probability = match outcome {
                1 => p_first,
                0 => p_tie,
                _ => p_second,
            };
            weight * probability.max(EPS).ln()
        })
        .collect()
}

fn fit_parameters(
    design: &DavidsonDesign,
    p: usize,
    tol: f64,
    max_iter: usize,
) -> Result<FitParameters, String> {
    let mut beta = vec![0.0; p];
    let mut gamma = 0.0;
    let mut converged = false;

    for _ in 0..max_iter {
        let (information, gradient) = information_and_gradient(design, &beta, gamma, p);
        let step = solve(information, &gradient, RIDGE)?;
        let mut delta = 0.0_f64;
        for (index, coefficient) in beta.iter_mut().enumerate() {
            let next = (*coefficient + step[index]).clamp(-MAX_ABILITY, MAX_ABILITY);
            delta = delta.max((next - *coefficient).abs());
            *coefficient = next;
        }
        let next_gamma = (gamma + step[p]).clamp(-MAX_LOG_TIE, MAX_LOG_TIE);
        delta = delta.max((next_gamma - gamma).abs());
        gamma = next_gamma;
        if delta < tol {
            converged = true;
            break;
        }
    }

    let (information, _) = information_and_gradient(design, &beta, gamma, p);
    let errors = standard_errors(&information, RIDGE);
    let std_errors = errors[..p].to_vec();
    let tie_parameter_se = errors[p] * gamma.exp();
    Ok((beta, gamma, std_errors, tie_parameter_se, converged))
}

fn validate(design: &DavidsonDesign) -> Result<(), String> {
    let n = design.outcome.len();
    if n == 0 {
        return Err(MISSING_COMPARISONS.to_string());
    }
    if design.levels.len() < 2 {
        return Err(min_items_error("Davidson"));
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

pub fn fit(design: &DavidsonDesign, options: &FitOptions) -> Result<DavidsonFit, String> {
    validate(design)?;
    if !options.tol.is_finite() || options.tol <= 0.0 {
        return Err(TOL_ERROR.to_string());
    }
    if options.max_iter == 0 {
        return Err(MAX_ITER_ERROR.to_string());
    }

    let p = design.levels.len() - 1;
    let (coefficients, gamma, std_errors, tie_parameter_se, converged) =
        fit_parameters(design, p, options.tol, options.max_iter)?;
    let tie_parameter = gamma.exp();
    let log_likelihood = log_prob_terms(design, &coefficients, gamma, p)
        .into_iter()
        .sum();
    let coef_names = design
        .levels
        .iter()
        .take(p)
        .map(|level| format!("{PLAYER_PREFIX}{level}"))
        .collect();

    Ok(DavidsonFit {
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
    let gamma = tie_parameter.ln();
    let mut first = Vec::with_capacity(left.len());
    let mut tie = Vec::with_capacity(left.len());
    let mut second = Vec::with_capacity(left.len());
    for (&left, &right) in left.iter().zip(right) {
        let (p_first, p_tie, p_second) = probabilities(
            ability(coefficients, left, p),
            ability(coefficients, right, p),
            gamma,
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
    let gamma = tie_parameter.ln();
    Ok(left
        .iter()
        .zip(right)
        .zip(outcome)
        .zip(weights)
        .map(|(((&left, &right), &outcome), &weight)| {
            let (p_first, p_tie, p_second) = probabilities(
                ability(coefficients, left, p),
                ability(coefficients, right, p),
                gamma,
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
