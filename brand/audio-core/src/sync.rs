//! Alignment runs on copies of analysis windows only. No samples are dropped
//! from the recognizer to compensate for clock drift.
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use realfft::{num_complex::Complex, RealFftPlanner};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::sync::Arc;

type Segment = (f64, f64, f64);
type Chunk = (f64, f64, Arc<[f32]>);
type Array<'py> = Bound<'py, PyArray1<f64>>;

fn local(segs: &[Segment], t: f64) -> f64 {
    let segment = segs
        .iter()
        .rev()
        .find(|&&(u, a, b)| a * u + b <= t)
        .or(segs.first());
    segment.map_or(t, |&(_, a, b)| (t - b) / a)
}

#[pyclass]
pub struct PcmRing {
    chunks: VecDeque<Chunk>,
    stereo: bool,
    #[pyo3(get)]
    maxlen: usize,
}

#[pyclass]
pub struct Window {
    chunks: Vec<Chunk>,
    rate: f64,
    segments: Vec<Segment>,
}

#[pymethods]
impl PcmRing {
    #[new]
    #[pyo3(signature=(maxlen, stereo=false))]
    fn new(maxlen: usize, stereo: bool) -> Self {
        Self {
            chunks: VecDeque::new(),
            maxlen,
            stereo,
        }
    }
    fn __len__(&self) -> usize {
        self.chunks.len()
    }
    fn clear(&mut self) {
        self.chunks.clear();
    }

    fn append(&mut self, item: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.maxlen == 0 {
            return Ok(());
        }
        let (t, u, pcm): (f64, f64, PyReadonlyArray1<'_, f32>) = if self.stereo {
            let (t, samples) = item.extract()?;
            (t, 0., samples)
        } else {
            item.extract()?
        };
        let owned = Arc::from(pcm.as_slice()?);
        if self.chunks.len() == self.maxlen {
            self.chunks.pop_front();
        }
        self.chunks.push_back((t, u, owned));
        Ok(())
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        i: isize,
    ) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        let i = if i < 0 {
            self.chunks.len() as isize + i
        } else {
            i
        };
        let (t, u, pcm) = self
            .chunks
            .get(i as usize)
            .ok_or_else(|| PyIndexError::new_err("PCM ring index"))?;
        let samples = PyArray1::from_slice(py, pcm);
        if self.stereo {
            (*t, samples).into_pyobject(py)
        } else {
            (*t, *u, samples).into_pyobject(py)
        }
    }

    fn oldest(&self, rate: f64) -> Option<f64> {
        self.chunks
            .front()
            .map(|(t, _, pcm)| t - pcm.len() as f64 / rate)
    }

    fn recent(&self, count: usize, rate: f64) -> Window {
        let start = self.chunks.len().saturating_sub(count);
        Window {
            chunks: self.chunks.range(start..).cloned().collect(),
            rate,
            segments: Vec::new(),
        }
    }

    // Under the engine lock only retain handles to overlapping chunks.
    fn window(&self, start: f64, end: f64, rate: f64, segments: Vec<Segment>) -> Window {
        let lo = local(&segments, start);
        let hi = local(&segments, end);
        let chunks = self
            .chunks
            .iter()
            .filter(|(_, u, x)| *u < hi && *u + x.len() as f64 / rate > lo)
            .cloned()
            .collect();
        Window {
            chunks,
            rate,
            segments,
        }
    }
}

#[pymethods]
impl Window {
    // The auxiliary stereo witness uses end-of-callback timestamps. Keep
    // that grid separate from PairEngine's mapped start-of-block clock.
    fn stereo_axes<'py>(
        &self,
        py: Python<'py>,
        aux: &Window,
        offset: f64,
    ) -> Option<(Array<'py>, Array<'py>, Array<'py>, Array<'py>)> {
        let start = |c: &Chunk| c.0 - c.2.len() as f64 / self.rate;
        let t0 = start(self.chunks.first()?);
        let n: usize = self.chunks.iter().map(|c| c.2.len()).sum();
        if start(aux.chunks.first()?) > t0 + 0.05
            || aux.chunks.last()?.0 < t0 + n as f64 / self.rate - 0.15
        {
            return None;
        }
        let values = |chunks: &[Chunk]| {
            chunks
                .iter()
                .flat_map(|c| c.2.iter().map(|&x| x as f64))
                .collect::<Vec<_>>()
        };
        let grid = (0..n).map(|i| t0 + i as f64 / self.rate + offset).collect();
        let x = values(&self.chunks);
        let y = values(&aux.chunks);
        let mut times = Vec::with_capacity(y.len());
        for (t, _, data) in &aux.chunks {
            let dur = data.len() as f64 / self.rate;
            times.extend((0..data.len()).map(|i| i as f64 / self.rate + t - dur));
        }
        Some((
            PyArray1::from_vec(py, x),
            PyArray1::from_vec(py, grid),
            PyArray1::from_vec(py, times),
            PyArray1::from_vec(py, y),
        ))
    }

    fn arrays<'py>(&self, py: Python<'py>) -> (Option<Array<'py>>, Option<Array<'py>>) {
        let size = self.chunks.iter().map(|(_, _, x)| x.len()).sum();
        if size == 0 {
            return (None, None);
        }
        let mut xs = Vec::with_capacity(size);
        let mut ts = Vec::with_capacity(size);
        for (_, u, x) in &self.chunks {
            let k = self.segments.partition_point(|s| s.0 <= *u);
            let &(_, a, b) = self
                .segments
                .get(k.saturating_sub(1))
                .unwrap_or(&(0., 1., 0.));
            if ts.last().is_some_and(|&last| a * u + b <= last) {
                continue;
            }
            xs.extend(x.iter().map(|&v| v as f64));
            ts.extend((0..x.len()).map(|i| a * (u + i as f64 / self.rate) + b));
        }
        (
            Some(PyArray1::from_vec(py, xs)),
            Some(PyArray1::from_vec(py, ts)),
        )
    }
}

#[pyfunction]
pub fn interpolate<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray1<'py, f64>,
    times: PyReadonlyArray1<'py, f64>,
    data: PyReadonlyArray1<'py, f64>,
) -> PyResult<Array<'py>> {
    let (ts, x) = (times.as_slice()?, data.as_slice()?);
    if ts.is_empty() || ts.len() != x.len() {
        return Err(PyValueError::new_err("unpaired clock grid"));
    }
    // Both axes are monotone. One linear pass, no binary search per sample.
    let mut j = 0;
    let out = grid
        .as_slice()?
        .iter()
        .map(|&t| {
            while j + 1 < ts.len() && ts[j + 1] <= t {
                j += 1;
            }
            if t <= ts[j] || j + 1 == ts.len() {
                return x[j];
            }
            x[j] + ((x[j + 1] - x[j]) / (ts[j + 1] - ts[j])) * (t - ts[j])
        })
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

// Cache plans and two window shapes, never a microphone signal.
#[derive(Default)]
struct Plans {
    planner: RealFftPlanner<f64>,
    hann: VecDeque<Vec<f64>>,
}
thread_local! { static PLANS: RefCell<Plans> = RefCell::new(Plans::default()); }

struct Params {
    nfft: usize,
    ml: usize,
    sep: usize,
    prom: usize,
    rate: f64,
    eps: f64,
    low: f64,
    high: f64,
    polarity: f64,
}
type Peak = (f64, i32, f64, f64, f64, f64, bool);

#[derive(Clone, Copy, PartialEq)]
enum Correlation {
    Pair,
    Stereo,
    Startup,
}

impl Plans {
    fn correlate(
        &mut self,
        mut x: Vec<f64>,
        mut y: Vec<f64>,
        p: &Params,
        mode: Correlation,
    ) -> Result<Option<Vec<f64>>, String> {
        let n = x.len();
        let fft = self.planner.plan_fft_forward(p.nfft);
        let inv = self.planner.plan_fft_inverse(p.nfft);
        if !self.hann.iter().any(|v| v.len() == n) {
            if self.hann.len() == 2 {
                self.hann.pop_front();
            }
            self.hann.push_back(
                (0..n)
                    .map(|i| 0.5 - 0.5 * (TAU * i as f64 / (n - 1) as f64).cos())
                    .collect(),
            );
        }
        let w = self.hann.iter().find(|v| v.len() == n).unwrap();
        let mut scratch =
            vec![Complex::default(); fft.get_scratch_len().max(inv.get_scratch_len())];
        let mut spectrum =
            |input: &mut Vec<f64>, windowed: bool| -> Result<Vec<Complex<f64>>, String> {
                let mean = input.iter().sum::<f64>() / n as f64;
                for (v, &window) in input.iter_mut().zip(w) {
                    *v = (*v - mean) * if windowed { window } else { 1. };
                }
                input.resize(p.nfft, 0.);
                let mut out = fft.make_output_vec();
                fft.process_with_scratch(input, &mut out, &mut scratch)
                    .map_err(|e| e.to_string())?;
                Ok(out)
            };
        let mut cross = spectrum(&mut x, true)?;
        let right = spectrum(&mut y, mode != Correlation::Startup)?;
        let mut peak_mag = 0.0_f64;
        for ((z, r), mag) in cross.iter_mut().zip(right).zip(&mut y) {
            *z = if mode == Correlation::Stereo {
                *z * r.conj()
            } else {
                z.conj() * r
            };
            *mag = z.norm_sqr().sqrt();
            peak_mag = peak_mag.max(*mag);
        }
        let eps = p.eps * peak_mag + 1e-12;
        let bin = 1. / (p.nfft as f64 * (1. / p.rate));
        if mode != Correlation::Startup {
            let mut any = false;
            for (j, (z, mag)) in cross.iter_mut().zip(y).enumerate() {
                let f = j as f64 * bin;
                let band = f >= p.low && f <= p.high;
                if mode == Correlation::Stereo {
                    // Keep the legacy witness's unmodified out-of-band bins.
                    if band && mag > 1e-12 {
                        *z /= mag;
                        any = true;
                    }
                } else if band {
                    *z /= mag + eps;
                } else {
                    *z = Complex::default();
                }
            }
            if mode == Correlation::Stereo && !any {
                return Ok(None);
            }
        }
        inv.process_with_scratch(&mut cross, &mut x, &mut scratch)
            .map_err(|e| e.to_string())?;
        for v in &mut x {
            *v /= p.nfft as f64;
        }
        Ok(Some(x))
    }

    fn analyze(&mut self, a: Vec<f64>, b: Vec<f64>, p: Params) -> Result<Peak, String> {
        let x = self.correlate(a, b, &p, Correlation::Pair)?.unwrap();
        let sq = x.iter().map(|v| v * v).sum::<f64>();
        let mut surf = [&x[p.nfft - p.ml..], &x[..=p.ml]].concat();
        let mut hi = 0;
        let mut lo = 0;
        for i in 1..surf.len() {
            if surf[i] > surf[hi] {
                hi = i;
            }
            if surf[i] < surf[lo] {
                lo = i;
            }
        }
        let (pol, k) = if -surf[lo] > p.polarity * surf[hi] {
            for v in &mut surf {
                *v = -*v;
            }
            (-1, lo)
        } else {
            (1, hi)
        };
        let edge = k == 0 || k + 1 == surf.len();
        let mut lag = k as f64 - p.ml as f64;
        let peak = surf[k];
        if !edge {
            let den = surf[k - 1] - 2. * peak + surf[k + 1];
            lag += (0.5 * (surf[k - 1] - surf[k + 1]) / (den + 1e-12)).clamp(-0.5, 0.5);
        }
        let core = ((0.0005 * p.rate) as usize).max(1);
        let mut second = 0.0_f64;
        let mut near = 0.0_f64;
        for (i, val) in surf.iter().enumerate() {
            let d = i.abs_diff(k);
            if d > p.sep {
                second = second.max(val.abs());
            }
            if d > core && d <= p.prom {
                near = near.max(val.abs());
            }
        }
        let prom = (1. - near / (peak + 1e-12)).clamp(0., 1.);
        let rms = (sq / p.nfft as f64).sqrt() + 1e-12;
        let height = peak / (rms * (p.nfft as f64).sqrt());
        let ratio = if second > 1e-12 { peak / second } else { 99. };
        Ok((lag, pol, peak, ratio, height, prom, edge))
    }
}

#[pyfunction]
pub fn gcc(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    ml: usize,
    sep: usize,
    prom: usize,
    rate: f64,
    eps: f64,
    low: f64,
    high: f64,
    polarity: f64,
) -> PyResult<Peak> {
    let (a, b) = (x.as_slice()?, y.as_slice()?);
    let win = a.len().min(b.len());
    if win < 2 || win > 524288 || ml > win / 2 {
        return Err(PyValueError::new_err("invalid GCC window"));
    }
    let nfft = (win + 2 * ml + 1).next_power_of_two();
    let p = Params {
        nfft,
        ml,
        sep,
        prom,
        rate,
        eps,
        low,
        high,
        polarity,
    };
    let (left, right) = (a[..win].to_vec(), b[..win].to_vec());
    py.allow_threads(move || PLANS.with(|s| s.borrow_mut().analyze(left, right, p)))
        .map_err(PyValueError::new_err)
}

// Unlike the pair engine, the independent stereo witness defines a positive
// local lag when B arrives first. Startup estimates use the opposite sign.
#[pyfunction]
pub fn stereo_lag(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    ml: usize,
    rate: f64,
    low: f64,
    high: f64,
    wide: bool,
) -> PyResult<Option<(f64, f64)>> {
    let (a, b) = (x.as_slice()?.to_vec(), y.as_slice()?.to_vec());
    if a.len() != b.len() || a.len() < 2 || ml == 0 || ml >= a.len() || a.len() > 524288 {
        return Ok(None);
    }
    let nfft = (a.len() + 1 + if wide { 2 * ml } else { 0 }).next_power_of_two();
    let p = Params {
        nfft,
        ml,
        rate,
        low,
        high,
        sep: 0,
        prom: 0,
        eps: 0.,
        polarity: 1.,
    };
    let mode = if wide {
        Correlation::Startup
    } else {
        Correlation::Stereo
    };
    py.allow_threads(move || {
        let cc = PLANS.with(|s| s.borrow_mut().correlate(a, b, &p, mode))?;
        let Some(cc) = cc else {
            return Ok(None);
        };
        let argmax = |values: &[f64]| {
            (1..values.len()).fold(0, |i, j| if values[j] > values[i] { j } else { i })
        };
        let pos = &cc[..=ml];
        let neg = &cc[nfft - ml..];
        let kp = argmax(pos);
        let kn = argmax(neg);
        let (values, k, mut lag) = if pos[kp] >= neg[kn] {
            (pos, kp, kp as f64)
        } else {
            (neg, kn, kn as f64 - ml as f64)
        };
        if !wide && k > 0 && k + 1 < values.len() {
            let den = values[k - 1] - 2. * values[k] + values[k + 1];
            lag -= (0.5 * (values[k - 1] - values[k + 1]) / (den + 1e-12)).clamp(-1., 1.);
        }
        let peak = cc[argmax(&cc)] / (cc.iter().map(|x| x.abs()).sum::<f64>() / nfft as f64 + 1e-9);
        Ok::<_, String>(Some((lag, peak)))
    })
    .map_err(PyValueError::new_err)
}
