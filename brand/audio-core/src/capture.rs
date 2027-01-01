//! One clock and one FIR state per opened device. No shared sample cursor.
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass]
#[derive(Default)]
pub struct InputClock {
    end: Option<f64>,
    adc_end: Option<f64>,
    host: Option<f64>,
    last_adc: Option<f64>,
    epoch: Option<f64>,
    offset: Option<f64>,
    late: u32,
    last_late: f64,
}

#[pymethods]
impl InputClock {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn advance(
        &mut self,
        now: f64,
        dur: f64,
        overflow: bool,
        block_s: f64,
        times: Option<(f64, f64)>,
    ) -> (f64, bool, u64) {
        let mut adc = None;
        let mut bias = 0.;
        if let Some((first, current)) = times {
            let age = current - first;
            let jump = (now - current - self.epoch.unwrap_or(now - current)).abs();
            if first.is_finite()
                && first > 0.
                && (0.0..2.0).contains(&age)
                && self.host.is_none_or(|h| current >= h)
                && self.last_adc.is_none_or(|a| first > a)
                && jump < 0.15
            {
                adc = Some(first);
                self.host = Some(current);
                self.last_adc = adc;
                self.epoch.get_or_insert(now - current);
                bias = now - current - (dur - age).max(0.);
            } else if current < self.host.unwrap_or(0.) || jump >= 0.15 {
                self.host = None;
                self.last_adc = None;
                self.epoch = None;
            }
        }
        if let (Some(a), Some(prev)) = (adc, self.adc_end) {
            if a - prev < -0.5 * dur || a - prev > 2. {
                adc = None;
            }
        }
        self.adc_end = adc.map(|a| a + dur);
        let expected = self.end.map_or(now, |e| e + dur);
        let target = match self.adc_end {
            Some(t) => t + *self.offset.get_or_insert(bias),
            None => {
                self.offset = None;
                now
            }
        };
        let late = target - expected;
        let catching_up = self.last_late - late > dur * 0.55;
        self.late = if late > 0.022_f64.max(0.7 * dur) && !catching_up {
            self.late + 1
        } else {
            0
        };
        self.last_late = late;
        let mut gap = 0;
        let end = if self.end.is_none() {
            target
        } else if overflow || self.late >= 5 {
            gap = (late.max(0.) / block_s).round_ties_even().max(1.) as u64;
            self.late = 0;
            expected.max(target)
        } else {
            let err = if adc.is_some() {
                late
            } else {
                late.min(0.) + (late - 0.010).max(0.)
            };
            expected + (0.01 * err).clamp(-0.00001, 0.00001)
        };
        self.end = Some(end);
        (end, adc.is_some(), gap)
    }
}

// Independent partial sums let the compiler vectorize on baseline x64 CPUs.
// The coefficients come from the same Kaiser window as the Python path.
fn dot(x: &[f32], taps: &[f32]) -> f32 {
    let mut sums = [0.0_f32; 8];
    let n = taps.len() / 8 * 8;
    let x = &x[..taps.len()];
    for (a, b) in x.chunks_exact(8).zip(taps.chunks_exact(8)) {
        for k in 0..8 {
            sums[k] += a[k] * b[k];
        }
    }
    let mut sum = sums.iter().sum::<f32>();
    for i in n..taps.len() {
        sum += x[i] * taps[i];
    }
    sum
}

#[pyclass]
pub struct CaptureBuffer {
    #[pyo3(get)]
    channel: Option<usize>,
    step: f64,
    pos: f64,
    base: i64,
    taps: Vec<f32>,
    history: Vec<f32>,
    pending: Vec<f32>,
    block: usize,
}

type Array<'py> = Bound<'py, PyArray1<f32>>;

impl CaptureBuffer {
    fn mix(&mut self, x: &[f32], channels: usize, scale: f32) -> Vec<f32> {
        let scaled = |s: f32| (s * scale).clamp(-1., 1.);
        if channels == 1 {
            return x.iter().copied().map(scaled).collect();
        }
        let mut power = vec![0_f32; channels];
        let mut avg = Vec::with_capacity(x.len() / channels);
        let mut energy = 0_f32;
        for frame in x.chunks_exact(channels) {
            let mut sum = 0_f32;
            for (p, &s) in power.iter_mut().zip(frame) {
                *p += s * s;
                sum += s;
            }
            let mean = sum / channels as f32;
            avg.push(scaled(mean));
            energy += mean * mean;
        }
        let mut best = 0;
        for k in 1..channels {
            if power[k] > power[best] {
                best = k;
            }
        }
        self.channel = self.channel.filter(|&i| i < channels);
        let p = power[best];
        if p < 1e-12 * avg.len() as f32 {
            if self.channel.is_none() && best == 0 && p == 0. {
                return avg;
            }
        } else if self.channel.map_or_else(
            || power.iter().any(|v| *v < 0.01 * p) || energy < 0.12 * p,
            |i| power[i] < 0.04 * p,
        ) {
            self.channel = Some(best);
        } else if self.channel.is_none() {
            return avg;
        }
        let i = self.channel.unwrap_or(best);
        for (s, row) in avg.iter_mut().zip(x.chunks_exact(channels)) {
            *s = scaled(row[i]);
        }
        avg
    }

    fn reset_filter(&mut self) {
        self.pos = 0.;
        self.base = -(self.taps.len() as i64 / 2);
        self.history.clear();
        self.history.resize(self.taps.len().saturating_sub(1), 0.);
        self.pending.clear();
    }

    fn resample(&mut self, mono: &[f32]) {
        if self.taps.is_empty() {
            self.pending.extend_from_slice(mono);
            return;
        }
        self.history.extend_from_slice(mono);
        // Need both neighbouring filtered samples even across callback boundaries.
        let last = self.base + self.history.len() as i64 - self.taps.len() as i64 - 1;
        let span = last as f64 - self.pos;
        if span < 0. {
            return;
        }
        let n = (span / self.step).floor() as usize + 1;
        let start = self.pos - self.base as f64;
        self.pending.reserve(n);
        for j in 0..n {
            let z = start + self.step * j as f64;
            let lo = z as usize;
            let frac = (z - lo as f64) as f32;
            let a = dot(&self.history[lo..], &self.taps);
            let sample = if frac == 0. {
                a
            } else {
                a * (1. - frac) + dot(&self.history[lo + 1..], &self.taps) * frac
            };
            self.pending.push(sample);
        }
        self.pos += self.step * n as f64;
        let cut = (self.pos.floor() as i64 - self.base).min(self.history.len() as i64);
        self.history.drain(..cut as usize);
        self.base += cut;
    }
}

#[pymethods]
impl CaptureBuffer {
    #[new]
    fn new(step: f64, block: usize, mut taps: Vec<f32>) -> PyResult<Self> {
        if !(0.01..=128.).contains(&step) || block == 0 || (!taps.is_empty() && taps.len() % 2 == 0)
        {
            return Err(PyValueError::new_err("invalid capture format"));
        }
        taps.reverse();
        let mut state = Self {
            channel: None,
            step,
            pos: 0.,
            base: 0,
            taps,
            history: Vec::new(),
            pending: Vec::new(),
            block,
        };
        state.reset_filter();
        Ok(state)
    }

    fn feed<'py>(
        &mut self,
        py: Python<'py>,
        input: PyReadonlyArray1<'py, f32>,
        channels: usize,
        scale: f32,
        reset: bool,
    ) -> PyResult<(Array<'py>, Vec<Array<'py>>)> {
        let x = input.as_slice()?;
        if channels == 0 || x.len() % channels != 0 {
            return Err(PyValueError::new_err("incomplete input frame"));
        }
        if reset {
            self.reset_filter();
        }
        let mono = self.mix(x, channels, scale);
        self.resample(&mono);
        let count = self.pending.len() / self.block;
        // The meter and each consumer can retain their buffers independently.
        let blocks = self
            .pending
            .chunks_exact(self.block)
            .map(|b| PyArray1::from_vec(py, b.to_vec()))
            .collect();
        self.pending.drain(..count * self.block);
        Ok((PyArray1::from_vec(py, mono), blocks))
    }
}
