//! Per-channel meter. Preserve the original frame boundaries (in particular
//! the 480-sample measurement within each 512-sample capture block).
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::VecDeque;

fn frame_metrics(samples: &[f32]) -> (f64, f32, usize) {
    let mut sums = [0_f64; 4];
    let mut peak = [0_f32; 4];
    let mut clipped = [0_usize; 4];
    for chunk in samples.chunks(4) {
        for (k, v) in chunk.iter().enumerate() {
            sums[k] += (*v * *v) as f64;
            peak[k] = peak[k].max(v.abs());
            clipped[k] += usize::from(v.abs() >= 0.985);
        }
    }
    let mean = sums.iter().sum::<f64>() as f32 / samples.len() as f32;
    let rms = mean.sqrt() as f64;
    let db = if rms.is_nan() {
        rms
    } else {
        20. * rms.max(1e-6).log10()
    };
    (
        db,
        peak.into_iter().fold(0_f32, f32::max),
        clipped.iter().sum(),
    )
}

#[pyfunction]
pub fn segment(x: PyReadonlyArray1<'_, f32>) -> PyResult<(f64, f32, f64)> {
    let x = x.as_slice()?;
    if x.is_empty() {
        return Ok((-120., 0., 0.));
    }
    let (db, peak, clips) = frame_metrics(x);
    Ok((db, peak, clips as f64 / x.len() as f64))
}

#[pyclass]
pub struct ChannelMeter {
    cap: usize,
    frame: usize,
    history: VecDeque<(f32, bool)>,
    clipped: usize,
    scratch: Vec<f32>,
}

#[pymethods]
impl ChannelMeter {
    #[new]
    fn new(frame: usize, cap: usize) -> PyResult<Self> {
        if frame == 0 || cap == 0 {
            return Err(PyValueError::new_err("empty meter"));
        }
        Ok(Self {
            cap,
            frame,
            history: VecDeque::new(),
            clipped: 0,
            scratch: Vec::new(),
        })
    }

    fn __len__(&self) -> usize {
        self.history.len()
    }
    fn clip_ratio(&self) -> f64 {
        self.clipped as f64 / self.history.len().max(1) as f64
    }

    fn feed(&mut self, x: PyReadonlyArray1<'_, f32>) -> PyResult<usize> {
        let x = x.as_slice()?;
        for frame in x.chunks_exact(self.frame) {
            let (db, _, clips) = frame_metrics(frame);
            if self.history.len() == self.cap {
                if let Some((_, true)) = self.history.pop_front() {
                    self.clipped -= 1;
                }
            }
            self.clipped += usize::from(clips > 3);
            self.history.push_back((db as f32, clips > 3));
        }
        Ok(x.len() / self.frame)
    }

    fn levels(&mut self) -> PyResult<(f32, f32)> {
        if self.history.is_empty() {
            return Err(PyValueError::new_err("empty levels"));
        }
        let v = &mut self.scratch;
        v.clear();
        v.extend(self.history.iter().map(|(v, _)| *v));
        // Interpolated 20th percentile. Reuse the same scratch for speech median.
        let p = (v.len() - 1) as f64 * 0.20;
        let k = p as usize;
        let frac = (p - k as f64) as f32;
        let (_, a, rest) = v.select_nth_unstable_by(k, f32::total_cmp);
        let b = rest.iter().copied().fold(f32::INFINITY, f32::min);
        let noise = if frac == 0. {
            *a
        } else if frac < 0.5 {
            *a + frac * (b - *a)
        } else {
            b - (1. - frac) * (b - *a)
        };
        v.retain(|x| *x > noise + 6.);
        let n = v.len();
        let speech = if n == 0 {
            -120.
        } else {
            let (lower, mid, _) = v.select_nth_unstable_by(n / 2, f32::total_cmp);
            if n % 2 == 1 {
                *mid
            } else {
                (*mid + lower.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.5
            }
        };
        Ok((noise, speech))
    }
}
