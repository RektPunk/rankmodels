use pyo3::prelude::*;

pub mod babington_smith;
pub mod benter;
pub mod bradley_terry;
pub(crate) mod constants;
pub mod davidson;
pub mod generalized_mallows;
pub(crate) mod linalg;
pub mod mallows;
pub mod mallows_bradley_terry;
pub mod mallows_cayley;
pub mod mallows_hamming;
pub(crate) mod numeric;
pub mod plackett_luce;
pub(crate) mod ranking;
pub mod rao_kupper;
pub mod thurstone;

use babington_smith::python::{
    PyBabingtonSmithFit, babington_smith_fit, babington_smith_log_prob, babington_smith_sample,
};
use benter::python::{
    PyBenterFit, benter_fit, benter_log_prob, benter_predict, benter_sample,
};
use bradley_terry::python::{
    PyBradleyTerryFit, bradley_terry_fit, bradley_terry_log_prob, bradley_terry_predict,
    bradley_terry_sample,
};
use davidson::python::{PyDavidsonFit, davidson_fit, davidson_log_prob, davidson_predict};
use generalized_mallows::python::{
    PyGeneralizedMallowsFit, generalized_mallows_fit, generalized_mallows_log_prob,
    generalized_mallows_sample,
};
use mallows::python::{PyMallowsFit, mallows_fit, mallows_log_prob, mallows_sample};
use mallows_bradley_terry::python::{
    PyMallowsBradleyTerryFit, mallows_bradley_terry_fit, mallows_bradley_terry_log_prob,
    mallows_bradley_terry_sample,
};
use mallows_cayley::python::{
    PyMallowsCayleyFit, mallows_cayley_fit, mallows_cayley_log_prob, mallows_cayley_sample,
};
use mallows_hamming::python::{
    PyMallowsHammingFit, mallows_hamming_fit, mallows_hamming_log_prob, mallows_hamming_sample,
};
use plackett_luce::python::{
    PyPlackettLuceFit, plackett_luce_fit, plackett_luce_log_prob, plackett_luce_predict,
    plackett_luce_sample,
};
use rao_kupper::python::{PyRaoKupperFit, rao_kupper_fit, rao_kupper_log_prob, rao_kupper_predict};
use thurstone::python::{
    PyThurstoneFit, thurstone_fit, thurstone_log_prob, thurstone_predict, thurstone_sample,
};

#[pymodule]
fn rankmodels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBenterFit>()?;
    m.add_class::<PyBradleyTerryFit>()?;
    m.add_class::<PyDavidsonFit>()?;
    m.add_class::<PyGeneralizedMallowsFit>()?;
    m.add_class::<PyMallowsFit>()?;
    m.add_class::<PyMallowsBradleyTerryFit>()?;
    m.add_class::<PyMallowsCayleyFit>()?;
    m.add_class::<PyMallowsHammingFit>()?;
    m.add_class::<PyPlackettLuceFit>()?;
    m.add_class::<PyBabingtonSmithFit>()?;
    m.add_class::<PyRaoKupperFit>()?;
    m.add_class::<PyThurstoneFit>()?;

    m.add_function(wrap_pyfunction!(babington_smith_fit, m)?)?;
    m.add_function(wrap_pyfunction!(babington_smith_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(babington_smith_sample, m)?)?;

    m.add_function(wrap_pyfunction!(benter_fit, m)?)?;
    m.add_function(wrap_pyfunction!(benter_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(benter_predict, m)?)?;
    m.add_function(wrap_pyfunction!(benter_sample, m)?)?;

    m.add_function(wrap_pyfunction!(bradley_terry_fit, m)?)?;
    m.add_function(wrap_pyfunction!(bradley_terry_predict, m)?)?;
    m.add_function(wrap_pyfunction!(bradley_terry_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(bradley_terry_sample, m)?)?;

    m.add_function(wrap_pyfunction!(davidson_fit, m)?)?;
    m.add_function(wrap_pyfunction!(davidson_predict, m)?)?;
    m.add_function(wrap_pyfunction!(davidson_log_prob, m)?)?;

    m.add_function(wrap_pyfunction!(generalized_mallows_fit, m)?)?;
    m.add_function(wrap_pyfunction!(generalized_mallows_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(generalized_mallows_sample, m)?)?;

    m.add_function(wrap_pyfunction!(mallows_fit, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_sample, m)?)?;

    m.add_function(wrap_pyfunction!(mallows_bradley_terry_fit, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_bradley_terry_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_bradley_terry_sample, m)?)?;

    m.add_function(wrap_pyfunction!(mallows_cayley_fit, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_cayley_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_cayley_sample, m)?)?;

    m.add_function(wrap_pyfunction!(mallows_hamming_fit, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_hamming_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(mallows_hamming_sample, m)?)?;

    m.add_function(wrap_pyfunction!(plackett_luce_fit, m)?)?;
    m.add_function(wrap_pyfunction!(plackett_luce_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(plackett_luce_predict, m)?)?;
    m.add_function(wrap_pyfunction!(plackett_luce_sample, m)?)?;

    m.add_function(wrap_pyfunction!(rao_kupper_fit, m)?)?;
    m.add_function(wrap_pyfunction!(rao_kupper_predict, m)?)?;
    m.add_function(wrap_pyfunction!(rao_kupper_log_prob, m)?)?;

    m.add_function(wrap_pyfunction!(thurstone_fit, m)?)?;
    m.add_function(wrap_pyfunction!(thurstone_predict, m)?)?;
    m.add_function(wrap_pyfunction!(thurstone_log_prob, m)?)?;
    m.add_function(wrap_pyfunction!(thurstone_sample, m)?)?;

    Ok(())
}
