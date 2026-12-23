use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::rao_kupper::model::{FitOptions, RaoKupperDesign, RaoKupperFit, fit, log_prob, predict};

#[pyclass(name = "RaoKupperFit")]
#[derive(Clone)]
pub struct PyRaoKupperFit {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    coef_names: Vec<String>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    tie_parameter: f64,
    #[pyo3(get)]
    tie_parameter_se: f64,
    #[pyo3(get)]
    items: Vec<String>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    converged: bool,
}

impl From<RaoKupperFit> for PyRaoKupperFit {
    fn from(model: RaoKupperFit) -> Self {
        Self {
            coefficients: model.coefficients,
            coef_names: model.coef_names,
            std_errors: model.std_errors,
            tie_parameter: model.tie_parameter,
            tie_parameter_se: model.tie_parameter_se,
            items: model.items,
            log_likelihood: model.log_likelihood,
            converged: model.converged,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (left, right, outcome, weights, items, tol=1e-10, max_iter=100))]
#[allow(clippy::too_many_arguments)]
pub fn rao_kupper_fit(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    outcome: Vec<i32>,
    weights: Vec<f64>,
    items: Vec<String>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyRaoKupperFit> {
    let design = RaoKupperDesign {
        left,
        right,
        outcome,
        weights,
        items,
    };
    let options = FitOptions { tol, max_iter };
    py.detach(move || fit(&design, &options))
        .map(PyRaoKupperFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (left, right, coefficients, tie_parameter))]
pub fn rao_kupper_predict(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    coefficients: Vec<f64>,
    tie_parameter: f64,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    py.detach(move || predict(&left, &right, &coefficients, tie_parameter))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (left, right, outcome, weights, coefficients, tie_parameter))]
#[allow(clippy::too_many_arguments)]
pub fn rao_kupper_log_prob(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    outcome: Vec<i32>,
    weights: Vec<f64>,
    coefficients: Vec<f64>,
    tie_parameter: f64,
) -> PyResult<Vec<f64>> {
    py.detach(move || {
        log_prob(
            &left,
            &right,
            &outcome,
            &weights,
            &coefficients,
            tie_parameter,
        )
    })
    .map_err(PyValueError::new_err)
}
