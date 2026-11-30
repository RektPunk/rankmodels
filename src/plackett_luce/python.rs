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
    abilities: Vec<f64>,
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
            abilities: fit.abilities,
            std_errors: fit.std_errors,
            items: fit.items,
            log_likelihood: fit.log_likelihood,
            converged: fit.converged,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (rankings, tol=1e-10, max_iter=100))]
pub fn plackett_luce_fit(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyPlackettLuceFit> {
    py.detach(move || fit(&rankings, tol, max_iter))
        .map(PyPlackettLuceFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (rankings, coefficients, items))]
pub fn plackett_luce_log_prob(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    coefficients: Vec<f64>,
    items: Vec<String>,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&rankings, &coefficients, &items))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (coefficients, left, right))]
pub fn plackett_luce_predict(
    py: Python<'_>,
    coefficients: Vec<f64>,
    left: Vec<usize>,
    right: Vec<usize>,
) -> PyResult<Vec<f64>> {
    py.detach(move || pairwise_probability(&coefficients, &left, &right))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (coefficients, items, n_samples=1, seed=42))]
pub fn plackett_luce_sample(
    py: Python<'_>,
    coefficients: Vec<f64>,
    items: Vec<String>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&coefficients, &items, n_samples, seed))
        .map_err(PyValueError::new_err)
}
