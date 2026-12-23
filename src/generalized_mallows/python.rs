use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::generalized_mallows::model::{GeneralizedMallowsFit, fit, log_prob};
use crate::generalized_mallows::sampling::sample;

#[pyclass(name = "GeneralizedMallowsFit")]
#[derive(Clone)]
pub struct PyGeneralizedMallowsFit {
    #[pyo3(get)]
    center: Vec<String>,
    #[pyo3(get)]
    phi: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
}

impl From<GeneralizedMallowsFit> for PyGeneralizedMallowsFit {
    fn from(fit: GeneralizedMallowsFit) -> Self {
        Self {
            center: fit.center,
            phi: fit.phi,
            log_likelihood: fit.log_likelihood,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (rankings, weights))]
pub fn generalized_mallows_fit(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    weights: Vec<f64>,
) -> PyResult<PyGeneralizedMallowsFit> {
    py.detach(move || fit(&rankings, &weights))
        .map(Into::into)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (rankings, center, phi))]
pub fn generalized_mallows_log_prob(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    center: Vec<String>,
    phi: Vec<f64>,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&rankings, &center, &phi))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (center, phi, n_samples=1, seed=42))]
pub fn generalized_mallows_sample(
    py: Python<'_>,
    center: Vec<String>,
    phi: Vec<f64>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&center, &phi, n_samples, seed))
        .map_err(PyValueError::new_err)
}
