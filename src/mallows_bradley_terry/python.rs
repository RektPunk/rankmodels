use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::mallows_bradley_terry::model::{MallowsBradleyTerryFit, fit, log_prob};
use crate::mallows_bradley_terry::sampling::sample;

#[pyclass(name = "MallowsBradleyTerryFit")]
#[derive(Clone)]
pub struct PyMallowsBradleyTerryFit {
    #[pyo3(get)]
    items: Vec<String>,
    #[pyo3(get)]
    abilities: Vec<f64>,
    #[pyo3(get)]
    probabilities: Vec<Vec<f64>>,
    #[pyo3(get)]
    n_rankings: usize,
    #[pyo3(get)]
    log_likelihood: f64,
}

impl From<MallowsBradleyTerryFit> for PyMallowsBradleyTerryFit {
    fn from(fit: MallowsBradleyTerryFit) -> Self {
        Self {
            items: fit.items,
            abilities: fit.abilities,
            probabilities: fit.probabilities,
            n_rankings: fit.n_rankings,
            log_likelihood: fit.log_likelihood,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (rankings, weights))]
pub fn mallows_bradley_terry_fit(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    weights: Vec<f64>,
) -> PyResult<PyMallowsBradleyTerryFit> {
    py.detach(move || fit(&rankings, &weights))
        .map(PyMallowsBradleyTerryFit::from)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (rankings, items, probabilities))]
pub fn mallows_bradley_terry_log_prob(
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
pub fn mallows_bradley_terry_sample(
    py: Python<'_>,
    items: Vec<String>,
    probabilities: Vec<Vec<f64>>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Vec<Vec<String>>> {
    py.detach(move || sample(&probabilities, &items, n_samples, seed))
        .map_err(PyValueError::new_err)
}
