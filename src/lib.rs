use pyo3::prelude::*;

pub mod bradley_terry;
pub mod mallows;

use bradley_terry::python::{
    PyBradleyTerryFit, bradley_terry_fit, bradley_terry_log_prob, bradley_terry_predict,
    bradley_terry_sample,
};
use mallows::python::{mallows_fit, mallows_log_prob, mallows_sample};

#[pymodule]
fn rankmodels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBradleyTerryFit>()?;
    m.add_function(wrap_pyfunction!(bradley_terry_fit, m)?)?;
    m.add_function(wrap_pyfunction!(bradley_terry_predict, m)?)?;
    m.add_function(wrap_pyfunction!(bradley_terry_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(bradley_terry_sample, m)?)?;

    m.add_function(wrap_pyfunction!(mallows_fit, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_sample, m)?)?;
    Ok(())
}
