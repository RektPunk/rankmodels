use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::mallows::estimation::{MallowsFit, fit};
use crate::mallows::probability::log_prob;

#[pyclass(name = "MallowsFit")]
#[derive(Clone)]
pub struct PyMallowsFit {
    #[pyo3(get)]
    pub center: Vec<String>,
    #[pyo3(get)]
    pub phi: f64,
    #[pyo3(get)]
    pub distance: u64,
    #[pyo3(get)]
    pub log_likelihood: f64,
}

impl From<MallowsFit> for PyMallowsFit {
    fn from(fit: MallowsFit) -> Self {
        Self {
            center: fit.center,
            phi: fit.phi,
            distance: fit.distance,
            log_likelihood: fit.log_likelihood,
        }
    }
}

#[pyfunction]
pub fn mallows_fit(py: Python<'_>, rankings: Vec<Vec<String>>) -> PyResult<PyMallowsFit> {
    let fit = py
        .detach(move || fit(&rankings))
        .map_err(PyValueError::new_err)?;

    Ok(fit.into())
}

#[pyfunction]
pub fn mallows_log_prob(
    py: Python<'_>,
    rankings: Vec<Vec<String>>,
    center: Vec<String>,
    phi: f64,
) -> PyResult<Vec<f64>> {
    py.detach(move || log_prob(&rankings, &center, phi))
        .map_err(PyValueError::new_err)
}
