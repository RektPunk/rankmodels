use crate::bradley_terry::linalg::{inverse_diag, solve};
use crate::bradley_terry::model::eta;

const RIDGE: f64 = 1e-10;
const EPS: f64 = 1e-12;

#[derive(Clone, Debug)]
pub struct Response {
    pub y: Vec<f64>,
    pub weights: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct PairDesign {
    pub left: Vec<usize>,
    pub right: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct GlmFit {
    pub coefficients: Vec<f64>,
    pub std_errors: Vec<f64>,
    pub deviance: f64,
    pub converged: bool,
}

pub fn logistic(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let value = eta.exp();
        value / (1.0 + value)
    }
}

fn dev_resid(y: f64, mu: f64, weight: f64) -> f64 {
    let observed = y.clamp(EPS, 1.0 - EPS);
    let fitted = mu.clamp(EPS, 1.0 - EPS);
    2.0 * weight
        * (observed * (observed / fitted).ln()
            + (1.0 - observed) * ((1.0 - observed) / (1.0 - fitted)).ln())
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
        let derivative = (mu * (1.0 - mu)).max(1e-10);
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
    for (index, row) in information.iter_mut().enumerate() {
        row[index] += RIDGE;
    }
    (information, rhs)
}

/// Fit binomial Bradley-Terry abilities by iteratively reweighted least squares.
pub fn fit(
    pairs: &PairDesign,
    response: &Response,
    p: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GlmFit, String> {
    let n = response.y.len();
    if n == 0 {
        return Err("at least one comparison is required".to_string());
    }
    if p == 0 {
        return Err("at least one coefficient is required".to_string());
    }
    if pairs.left.len() != n || pairs.right.len() != n || response.weights.len() != n {
        return Err("design and response must have the same number of rows".to_string());
    }
    if pairs
        .left
        .iter()
        .chain(&pairs.right)
        .any(|&column| column > p)
    {
        return Err("pair column must be a player or the baseline".to_string());
    }
    if pairs
        .left
        .iter()
        .zip(&pairs.right)
        .any(|(&left, &right)| left == right)
    {
        return Err("a player cannot be compared with itself".to_string());
    }
    if response
        .y
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err("y must contain finite probabilities in [0, 1]".to_string());
    }
    if response
        .weights
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err("weights must be finite and non-negative".to_string());
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err("tol must be a positive finite number".to_string());
    }
    if max_iter == 0 {
        return Err("max_iter must be at least one".to_string());
    }

    let mut beta = vec![0.0; p];
    let mut converged = false;
    let mut working_weights = vec![0.0; n];

    for _ in 0..max_iter {
        let (information, rhs) =
            information_and_rhs(pairs, response, &beta, p, &mut working_weights);
        let next = solve(information, &rhs, 0.0)?;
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
    let variances = inverse_diag(&information).unwrap_or_else(|_| vec![f64::NAN; p]);
    let std_errors = variances
        .into_iter()
        .map(|value| {
            if value.is_finite() && value > 0.0 {
                value.sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();

    let deviance = (0..n)
        .map(|index| {
            let eta_i = eta(pairs.left[index], pairs.right[index], &beta);
            dev_resid(response.y[index], logistic(eta_i), response.weights[index])
        })
        .sum();

    Ok(GlmFit {
        coefficients: beta,
        std_errors,
        deviance,
        converged,
    })
}
