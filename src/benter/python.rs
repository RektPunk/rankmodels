use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::benter::model::{BenterFit, fit, log_prob, pairwise_probability};
use crate::benter::sampling::sample;

#[pyclass(name = "BenterFit")]
#[derive(Clone)]
pub struct PyBenterFit {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    coef_names: Vec<String>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    damping: Vec<f64>,
    #[pyo3(get)]
    damping_se: Vec<f64>,
    #[pyo3(get)]
    items: Vec<String>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    converged: bool,
}

impl From<BenterFit> for PyBenterFit {
    fn from(fit: BenterFit) -> Self {
        Self {
            coefficients: fit.coefficients,
            coef_names: fit.coef_names,
            std_errors: fit.std_errors,
            damping: fit.damping,
            damping_se: fit.damping_se,
            items: fit.items,
            log_likelihood: fit.log_likelihood,
            converged: fit.converged,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (rankings, weights, tol=1e-10, max_iter=100))]
pub fn benter_fit(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    weights: Vec<f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyBenterFit> {
    py.detach(move || fit(&rankings, &weights, tol, max_iter))
        .map(PyBenterFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (rankings, coefficients, items, damping))]
pub fn benter_log_prob(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    coefficients: Vec<f64>,
    items: Vec<String>,
    damping: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&rankings, &coefficients, &items, &damping))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (coefficients, left, right))]
pub fn benter_predict(
    py: Python<'_>,
    coefficients: Vec<f64>,
    left: Vec<usize>,
    right: Vec<usize>,
) -> PyResult<Vec<f64>> {
    py.detach(move || pairwise_probability(&coefficients, &left, &right))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (coefficients, items, damping, n_samples=1, seed=42))]
pub fn benter_sample(
    py: Python<'_>,
    coefficients: Vec<f64>,
    items: Vec<String>,
    damping: Vec<f64>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&coefficients, &items, &damping, n_samples, seed))
        .map_err(PyValueError::new_err)
}
