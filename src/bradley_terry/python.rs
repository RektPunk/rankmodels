use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::bradley_terry::model::{BradleyTerryFit, BtDesign, FitOptions, fit, log_prob, predict};
use crate::bradley_terry::sampling::sample;

#[pyclass(name = "BradleyTerryFit")]
#[derive(Clone)]
pub struct PyBradleyTerryFit {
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

impl From<BradleyTerryFit> for PyBradleyTerryFit {
    fn from(model: BradleyTerryFit) -> Self {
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
pub fn bradley_terry_fit(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    y: Vec<f64>,
    weights: Vec<f64>,
    items: Vec<String>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyBradleyTerryFit> {
    let design = BtDesign {
        left,
        right,
        y,
        weights,
        items,
    };
    let options = FitOptions { tol, max_iter };
    py.detach(move || fit(&design, &options))
        .map(PyBradleyTerryFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (left, right, coefficients))]
pub fn bradley_terry_predict(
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
pub fn bradley_terry_log_prob(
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
pub fn bradley_terry_sample(
    py: Python<'_>,
    items: Vec<String>,
    abilities: Vec<f64>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&items, &abilities, n_samples, seed))
        .map_err(PyValueError::new_err)
}
