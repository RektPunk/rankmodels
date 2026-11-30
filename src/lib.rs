use pyo3::prelude::*;

pub mod mallows;

#[pymodule]
fn rankmodels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mallows::python::mallows_fit, m)?)?;
    m.add_function(wrap_pyfunction!(mallows::python::mallows_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(mallows::python::mallows_sample, m)?)?;
    Ok(())
}
