use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::davidson::model::{DavidsonDesign, DavidsonFit, FitOptions, fit, log_prob, predict};

#[pyclass(name = "DavidsonFit")]
#[derive(Clone)]
pub struct PyDavidsonFit {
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
    levels: Vec<String>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    converged: bool,
}

impl From<DavidsonFit> for PyDavidsonFit {
    fn from(model: DavidsonFit) -> Self {
        Self {
            coefficients: model.coefficients,
            coef_names: model.coef_names,
            std_errors: model.std_errors,
            tie_parameter: model.tie_parameter,
            tie_parameter_se: model.tie_parameter_se,
            levels: model.levels,
            log_likelihood: model.log_likelihood,
            converged: model.converged,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (left, right, outcome, weights, levels, tol=1e-10, max_iter=100))]
#[allow(clippy::too_many_arguments)]
pub fn davidson_fit(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    outcome: Vec<i32>,
    weights: Vec<f64>,
    levels: Vec<String>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyDavidsonFit> {
    let design = DavidsonDesign {
        left,
        right,
        outcome,
        weights,
        levels,
    };
    let options = FitOptions { tol, max_iter };
    py.detach(move || fit(&design, &options))
        .map(PyDavidsonFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (coefficients, tie_parameter, left, right))]
pub fn davidson_predict(
    py: Python<'_>,
    coefficients: Vec<f64>,
    tie_parameter: f64,
    left: Vec<usize>,
    right: Vec<usize>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    py.detach(move || predict(&coefficients, tie_parameter, &left, &right))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (coefficients, tie_parameter, left, right, outcome, weights))]
#[allow(clippy::too_many_arguments)]
pub fn davidson_log_prob(
    py: Python<'_>,
    coefficients: Vec<f64>,
    tie_parameter: f64,
    left: Vec<usize>,
    right: Vec<usize>,
    outcome: Vec<i32>,
    weights: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(move || {
        log_prob(
            &coefficients,
            tie_parameter,
            &left,
            &right,
            &outcome,
            &weights,
        )
    })
    .map_err(PyValueError::new_err)
}
