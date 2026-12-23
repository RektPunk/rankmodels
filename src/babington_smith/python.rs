use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::babington_smith::model::{BabingtonSmithFit, fit, log_prob};
use crate::babington_smith::sampling::sample;

#[pyclass(name = "BabingtonSmithFit")]
#[derive(Clone)]
pub struct PyBabingtonSmithFit {
    #[pyo3(get)]
    items: Vec<String>,
    #[pyo3(get)]
    probabilities: Vec<Vec<f64>>,
    #[pyo3(get)]
    n_rankings: usize,
    #[pyo3(get)]
    log_likelihood: f64,
}

impl From<BabingtonSmithFit> for PyBabingtonSmithFit {
    fn from(fit: BabingtonSmithFit) -> Self {
        Self {
            items: fit.items,
            probabilities: fit.probabilities,
            n_rankings: fit.n_rankings,
            log_likelihood: fit.log_likelihood,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (rankings, weights))]
pub fn babington_smith_fit(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    weights: Vec<f64>,
) -> PyResult<PyBabingtonSmithFit> {
    py.detach(move || fit(&rankings, &weights))
        .map(PyBabingtonSmithFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (rankings, items, probabilities))]
pub fn babington_smith_log_prob(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    items: Vec<String>,
    probabilities: Vec<Vec<f64>>,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&rankings, &items, &probabilities))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (items, probabilities, n_samples=1, seed=42))]
pub fn babington_smith_sample(
    py: Python<'_>,
    items: Vec<String>,
    probabilities: Vec<Vec<f64>>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&probabilities, &items, n_samples, seed))
        .map_err(PyValueError::new_err)
}
