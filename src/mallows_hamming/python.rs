use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::mallows_hamming::model::{MallowsHammingFit, fit, log_prob};
use crate::mallows_hamming::sampling::sample;

#[pyclass(name = "MallowsHammingFit")]
#[derive(Clone)]
pub struct PyMallowsHammingFit {
    #[pyo3(get)]
    center: Vec<String>,
    #[pyo3(get)]
    phi: f64,
    #[pyo3(get)]
    distance: f64,
    #[pyo3(get)]
    log_likelihood: f64,
}

impl From<MallowsHammingFit> for PyMallowsHammingFit {
    fn from(fit: MallowsHammingFit) -> Self {
        Self {
            center: fit.center,
            phi: fit.phi,
            distance: fit.distance,
            log_likelihood: fit.log_likelihood,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (rankings, weights))]
pub fn mallows_hamming_fit(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    weights: Vec<f64>,
) -> PyResult<PyMallowsHammingFit> {
    let fit = py
        .detach(move || fit(&rankings, &weights))
        .map_err(PyValueError::new_err)?;
    Ok(fit.into())
}

#[pyfunction]
#[pyo3(signature = (rankings, center, phi))]
pub fn mallows_hamming_log_prob(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    center: Vec<String>,
    phi: f64,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&rankings, &center, phi))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (center, phi, n_samples=1, seed=42))]
pub fn mallows_hamming_sample(
    py: Python<'_>,
    center: Vec<String>,
    phi: f64,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&center, phi, n_samples, seed))
        .map_err(PyValueError::new_err)
}
