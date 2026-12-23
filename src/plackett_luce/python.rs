use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::plackett_luce::model::{PlackettLuceFit, fit, log_prob, pairwise_probability};
use crate::plackett_luce::sampling::sample;

#[pyclass(name = "PlackettLuceFit")]
#[derive(Clone)]
pub struct PyPlackettLuceFit {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    coef_names: Vec<String>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    items: Vec<String>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    converged: bool,
}

impl From<PlackettLuceFit> for PyPlackettLuceFit {
    fn from(fit: PlackettLuceFit) -> Self {
        Self {
            coefficients: fit.coefficients,
            coef_names: fit.coef_names,
            std_errors: fit.std_errors,
            items: fit.items,
            log_likelihood: fit.log_likelihood,
            converged: fit.converged,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (rankings, weights, tol=1e-10, max_iter=100))]
pub fn plackett_luce_fit(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    weights: Vec<f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyPlackettLuceFit> {
    py.detach(move || fit(&rankings, &weights, tol, max_iter))
        .map(PyPlackettLuceFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (rankings, items, coefficients))]
pub fn plackett_luce_log_prob(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    items: Vec<String>,
    coefficients: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&rankings, &items, &coefficients))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (left, right, coefficients))]
pub fn plackett_luce_predict(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    coefficients: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(move || pairwise_probability(&left, &right, &coefficients))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (items, coefficients, n_samples=1, seed=42))]
pub fn plackett_luce_sample(
    py: Python<'_>,
    items: Vec<String>,
    coefficients: Vec<f64>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&items, &coefficients, n_samples, seed))
        .map_err(PyValueError::new_err)
}
