//! Optional per-channel spectral gate. A fixed overlap-add buffer and a
//! bounded history of power spectra replace many small NumPy allocations.
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use realfft::{num_complex::Complex, ComplexToReal, RealFftPlanner, RealToComplex};
use std::collections::VecDeque;
use std::sync::Arc;

#[pyclass]
pub struct Gate {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    window: Vec<f32>,
    power: VecDeque<Vec<f32>>,
    cap: usize,
    over: f32,
    floor: f32,
    since: usize,
    noise: Vec<f32>,
    column: Vec<f32>,
    pending: Vec<f32>,
    previous: Vec<f32>,
    overlap: Vec<f32>,
    frame: Vec<f32>,
    bins: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

impl Gate {
    fn refresh(&mut self) {
        self.since = 0;
        let n = self.power.len();
        if n < 40 {
            return;
        }
        self.noise.clear();
        for k in 0..self.bins.len() {
            self.column.clear();
            self.column.extend(self.power.iter().map(|r| r[k]));
            let (lower, mid, _) = self.column.select_nth_unstable_by(n / 2, f32::total_cmp);
            self.noise.push(if n % 2 == 1 {
                *mid
            } else {
                (*mid + lower.iter().copied().fold(0., f32::max)) * 0.5
            });
        }
    }

    fn filter(&mut self, input: &[f32]) -> Result<Vec<f32>, String> {
        self.pending.extend_from_slice(input);
        let n = self.window.len();
        let hop = n / 2;
        let count = self.pending.len() / hop;
        let mut out = Vec::with_capacity(count * hop);
        for j in 0..count {
            let chunk = &self.pending[j * hop..(j + 1) * hop];
            for i in 0..hop {
                self.frame[i] = self.previous[i] * self.window[i];
                self.frame[i + hop] = chunk[i] * self.window[i + hop];
            }
            self.previous.copy_from_slice(chunk);
            self.forward
                .process_with_scratch(&mut self.frame, &mut self.bins, &mut self.scratch)
                .map_err(|e| e.to_string())?;
            let mut ps = if self.power.len() == self.cap {
                self.power.pop_front().unwrap()
            } else {
                Vec::with_capacity(self.bins.len())
            };
            ps.clear();
            ps.extend(self.bins.iter().map(|z| z.norm_sqr()));
            self.power.push_back(ps);
            self.since += 1;
            if self.noise.is_empty() || self.since >= 128 {
                self.refresh();
            }
            if !self.noise.is_empty() {
                let ps = self.power.back().unwrap();
                for ((z, floor), v) in self.bins.iter_mut().zip(&self.noise).zip(ps) {
                    let gain = (1. - self.over * floor / (v + 1e-12)).clamp(self.floor, 1.);
                    *z *= gain;
                }
            }
            self.inverse
                .process_with_scratch(&mut self.bins, &mut self.frame, &mut self.scratch)
                .map_err(|e| e.to_string())?;
            for i in 0..hop {
                out.push(self.overlap[i] + self.frame[i] * self.window[i] / n as f32);
                self.overlap[i] = self.frame[hop + i] * self.window[hop + i] / n as f32;
            }
        }
        self.pending.drain(..count * hop);
        Ok(out)
    }
}

#[pymethods]
impl Gate {
    #[new]
    fn new(window: Vec<f32>, cap: usize, over: f32, floor: f32) -> PyResult<Self> {
        let n = window.len();
        if !(2..=16384).contains(&n) || n % 2 != 0 || cap < 40 || !(0.0..=1.).contains(&floor) {
            return Err(PyValueError::new_err("invalid filter parameters"));
        }
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let scratch =
            vec![Complex::default(); forward.get_scratch_len().max(inverse.get_scratch_len())];
        let bins = forward.make_output_vec();
        Ok(Self {
            forward,
            inverse,
            window,
            cap,
            over,
            floor,
            since: 0,
            power: VecDeque::new(),
            previous: vec![0.; n / 2],
            overlap: vec![0.; n / 2],
            frame: vec![0.; n],
            scratch,
            bins,
            pending: Vec::new(),
            noise: Vec::new(),
            column: Vec::new(),
        })
    }

    fn __len__(&self) -> usize {
        self.power.len()
    }

    fn process<'py>(
        &mut self,
        py: Python<'py>,
        input: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let x = input.as_slice()?.to_vec();
        let out = py
            .allow_threads(|| self.filter(&x))
            .map_err(PyValueError::new_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    fn clear(&mut self) {
        self.power.clear();
        self.since = 0;
        self.pending.fill(0.);
        self.pending.clear();
        self.noise.clear();
        self.column.clear();
        self.previous.fill(0.);
        self.overlap.fill(0.);
        self.frame.fill(0.);
        self.bins.fill(Complex::default());
        self.scratch.fill(Complex::default());
    }
}
