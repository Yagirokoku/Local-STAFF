use pyo3::prelude::*;
mod capture;
mod gate;
mod hybrid;
mod jobs;
mod meter;
mod physical;
mod queue;
mod scan;
mod sync;
mod tiny;
mod turn;

#[pymodule]
fn _staff_audio(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hybrid::hybrid_matches, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid::hybrid_gap, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid::hybrid_prefix_gap, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid::hybrid_protected, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid::hybrid_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid::hybrid_witness, m)?)?;
    m.add_class::<capture::CaptureBuffer>()?;
    m.add_class::<gate::Gate>()?;
    m.add_class::<capture::InputClock>()?;
    m.add_class::<queue::FrameQueue>()?;
    m.add_class::<scan::AuxRun>()?;
    m.add_class::<turn::TurnBuffer>()?;
    m.add_class::<tiny::TinyModel>()?;
    m.add_class::<tiny::TinyLid>()?;
    m.add_class::<tiny::TinyStream>()?;
    m.add_class::<jobs::TranslationJobs>()?;
    m.add_class::<meter::ChannelMeter>()?;
    m.add_function(wrap_pyfunction!(meter::segment, m)?)?;
    m.add_class::<physical::Levels>()?;
    m.add_function(wrap_pyfunction!(physical::valid, m)?)?;
    m.add_function(wrap_pyfunction!(physical::rms, m)?)?;
    m.add_function(wrap_pyfunction!(physical::peak, m)?)?;
    m.add_function(wrap_pyfunction!(physical::median, m)?)?;
    m.add_function(wrap_pyfunction!(physical::drift, m)?)?;
    m.add_function(wrap_pyfunction!(physical::stats, m)?)?;
    m.add_function(wrap_pyfunction!(physical::processing, m)?)?;
    m.add_function(wrap_pyfunction!(physical::direction, m)?)?;
    m.add_function(wrap_pyfunction!(physical::solo, m)?)?;
    m.add_function(wrap_pyfunction!(physical::cardioid_confidence, m)?)?;
    m.add_class::<sync::PcmRing>()?;
    m.add_function(wrap_pyfunction!(sync::gcc, m)?)?;
    m.add_function(wrap_pyfunction!(sync::stereo_lag, m)?)?;
    m.add_function(wrap_pyfunction!(sync::interpolate, m)?)?;
    m.add("ABI", 1)
}
