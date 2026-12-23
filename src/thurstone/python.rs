use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::thurstone::model::{FitOptions, ThurstoneDesign, ThurstoneFit, fit, log_prob, predict};
use crate::thurstone::sampling::sample;

#[pyclass(name = "ThurstoneFit")]
#[derive(Clone)]
pub struct PyThurstoneFit {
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

impl From<ThurstoneFit> for PyThurstoneFit {
    fn from(model: ThurstoneFit) -> Self {
        Self {
            coefficients: model.coefficients,
            coef_names: model.coef_names,
            std_errors: model.std_errors,
            items: model.items,
            log_likelihood: model.log_likelihood,
            converged: model.converged,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (left, right, y, weights, items, tol=1e-10, max_iter=100))]
#[allow(clippy::too_many_arguments)]
pub fn thurstone_fit(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    y: Vec<f64>,
    weights: Vec<f64>,
    items: Vec<String>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyThurstoneFit> {
    let design = ThurstoneDesign {
        left,
        right,
        y,
        weights,
        items,
    };
    let options = FitOptions { tol, max_iter };
    py.detach(move || fit(&design, &options))
        .map(PyThurstoneFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (left, right, coefficients))]
pub fn thurstone_predict(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    coefficients: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(move || predict(&left, &right, &coefficients))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (left, right, y, weights, coefficients))]
pub fn thurstone_log_prob(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    y: Vec<f64>,
    weights: Vec<f64>,
    coefficients: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&left, &right, &y, &weights, &coefficients))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (items, abilities, n_samples=1, seed=42))]
pub fn thurstone_sample(
    py: Python<'_>,
    items: Vec<String>,
    abilities: Vec<f64>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&items, &abilities, n_samples, seed))
        .map_err(PyValueError::new_err)
}
