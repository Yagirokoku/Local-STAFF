//! Physical evidence only. A direction is never voice enrollment or a role.
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::VecDeque;

fn middle(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let n = v.len();
    let (lower, m, _) = v.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        *m
    } else {
        (*m + lower.iter().copied().fold(f64::NEG_INFINITY, f64::max)) * 0.5
    }
}

#[pyfunction]
pub fn median(mut x: Vec<f64>) -> f64 {
    middle(&mut x)
}

#[pyfunction]
pub fn drift(mut x: Vec<f64>, limit: f64) -> (f64, f64) {
    let m = middle(&mut x);
    let mut errors: Vec<_> = x.iter().map(|v| (v - m).abs()).collect();
    let mad = middle(&mut errors);
    x.retain(|v| (v - m).abs() <= limit * (1.4826 * mad + 1e-9));
    (if x.is_empty() { m } else { middle(&mut x) }, mad)
}

#[pyfunction]
pub fn valid(x: PyReadonlyArray1<'_, f32>) -> PyResult<bool> {
    Ok(x.as_slice()?.iter().all(|v| v.is_finite()))
}

fn metrics(input: &[f32]) -> (f64, f64) {
    let mut sq = [0.0_f64; 4];
    let mut peak = [0.0_f32; 4];
    for block in input.chunks_exact(4) {
        for k in 0..4 {
            let s = block[k] as f64;
            sq[k] += s * s;
            peak[k] = peak[k].max(block[k].abs());
        }
    }
    let mut total = sq.iter().sum::<f64>();
    let mut pk = peak.into_iter().fold(0_f32, f32::max);
    for &v in &input[input.len() / 4 * 4..] {
        total += v as f64 * v as f64;
        pk = pk.max(v.abs());
    }
    ((total / input.len() as f64).sqrt(), pk as f64)
}

#[pyfunction]
pub fn rms(x: PyReadonlyArray1<'_, f32>) -> PyResult<f64> {
    Ok(metrics(x.as_slice()?).0)
}

#[pyfunction]
pub fn peak(x: PyReadonlyArray1<'_, f32>) -> PyResult<f64> {
    Ok(metrics(x.as_slice()?).1)
}

#[pyclass]
pub struct Levels {
    values: VecDeque<f64>,
    scratch: Vec<f64>,
    cap: usize,
}

#[pymethods]
impl Levels {
    #[new]
    fn new(cap: usize) -> PyResult<Self> {
        if cap < 8 {
            return Err(PyValueError::new_err("short noise history"));
        }
        Ok(Self {
            values: VecDeque::new(),
            scratch: Vec::new(),
            cap,
        })
    }

    fn __len__(&self) -> usize {
        self.values.len()
    }
    fn clear(&mut self) {
        self.values.clear();
        self.scratch.clear();
    }

    fn analyze(
        &mut self,
        x: PyReadonlyArray1<'_, f32>,
        silence: f64,
        bias: f64,
        smoothing: f64,
        snr: f64,
        previous: Option<f64>,
    ) -> PyResult<(f64, f64, Option<f64>, bool)> {
        let (r, p) = metrics(x.as_slice()?);
        let db = 20. * (r + 1e-9).log10();
        let pk = if p > 0. { 20. * p.log10() } else { -180. };
        let mut floor = previous;
        if db >= silence {
            if self.values.len() == self.cap {
                self.values.pop_front();
            }
            self.values.push_back(db);
            if self.values.len() >= 8 {
                self.scratch.clear();
                self.scratch.extend(&self.values);
                let k = (self.scratch.len() / 10).max(1);
                let (low, _, _) = self.scratch.select_nth_unstable_by(k, f64::total_cmp);
                let target = low.iter().sum::<f64>() / k as f64 + bias;
                floor = Some(previous.map_or(target, |v| v + smoothing * (target - v)));
            }
        }
        Ok((db, pk, floor, floor.is_some_and(|f| db > f + snr)))
    }
}

// Outcome codes: 0 accepted, 1 relative tie, 2 unstable, 3 needs clean SNR
// on both sides. Pending votes cannot enroll a speaker or bypass a veto.
#[pyfunction]
pub fn direction(
    mut signed: Vec<f64>,
    direction_db: f64,
    relative_db: f64,
    stability: f64,
    min_windows: usize,
    separation: Option<f64>,
) -> PyResult<(usize, usize, f64, u8, f64)> {
    let n = signed.len();
    if n == 0 {
        return Err(PyValueError::new_err("empty votes"));
    }
    let vp = signed.iter().filter(|&&x| x > direction_db).count();
    let vn = signed.iter().filter(|&&x| x < -direction_db).count();
    let delta = middle(&mut signed);
    let votes = vp.max(vn);
    let ratio = votes as f64 / n as f64;
    let adaptive = separation.is_some_and(|sep| {
        n >= 2 * min_windows
            && ratio < stability
            && delta.abs() >= relative_db
            && (delta.abs() - sep / 2.).abs() <= sep / 2.
            && sep >= 2. * relative_db
            && votes >= min_windows
            && votes * 2 > n
            && votes as f64 >= 0.8 * (vp + vn) as f64
            && (vp > vn) == (delta > 0.)
    });
    let status = if adaptive {
        3
    } else if vp == vn {
        1
    } else if ratio < stability {
        2
    } else if delta.abs() < relative_db {
        1
    } else {
        0
    };
    let confidence = (0.40 + (ratio - 0.5) + (delta.abs() - relative_db) / 16.).min(0.75);
    Ok((vp, vn, delta, status, confidence))
}

#[pyfunction]
pub fn solo(
    rows: Vec<(bool, bool, bool, bool)>,
    min_windows: usize,
    cardioid_windows: usize,
) -> Option<&'static str> {
    let n = rows.len();
    if n < min_windows {
        return None;
    }
    let mut active = [0; 2];
    let mut quiet = [0; 2];
    for (aa, ab, qa, qb) in rows {
        active[0] += aa as usize;
        active[1] += ab as usize;
        quiet[0] += qa as usize;
        quiet[1] += qb as usize;
    }
    for side in 0..2 {
        if active[side] >= cardioid_windows && active[side] * 2 > n && quiet[1 - side] * 2 > n {
            return Some(if side == 0 { "a" } else { "b" });
        }
    }
    None
}

#[pyfunction]
pub fn cardioid_confidence(active: usize, n: usize, mut margins: Vec<f64>, threshold: f64) -> f64 {
    let margin = if margins.is_empty() {
        0.
    } else {
        middle(&mut margins) - threshold
    };
    (0.45 + 0.2 * (active as f64 / n as f64) + margin.max(0.) / 24.).min(0.75)
}

// An analysis window is a tuple in Python. Receive indices from acengine so
// changes to its layout cannot silently swap the two microphone channels.
#[derive(Default)]
struct Stats {
    levels: Vec<f64>,
    floors: Vec<f64>,
    loud: Vec<f64>,
    on: Option<f64>,
    off: Option<f64>,
    voiced: usize,
    frames: usize,
    clip: usize,
    gap: bool,
    loss: bool,
    active: usize,
    quiet: usize,
}

fn maybe_mid(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        None
    } else {
        Some(middle(v))
    }
}

#[pyfunction]
pub fn stats<'py>(
    py: Python<'py>,
    windows: &Bound<'py, PyAny>,
    cols: [usize; 12],
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use pyo3::types::PyDict;
    let [level, floor, loud, on, off, voiced, frames, clip, gap, loss, active, quiet] = cols;
    let mut sides = [Stats::default(), Stats::default()];
    let mut count = 0;
    for row in windows.try_iter()? {
        let row = row?;
        count += 1;
        for (i, s) in sides.iter_mut().enumerate() {
            let num = |k: usize| row.get_item(k + i)?.extract::<Option<f64>>();
            s.levels.extend(num(level)?);
            s.floors.extend(num(floor)?);
            s.loud.extend(num(loud)?);
            if let Some(v) = num(on)? {
                s.on = Some(s.on.map_or(v, |x| x.min(v)));
            }
            if let Some(v) = num(off)? {
                s.off = Some(s.off.map_or(v, |x| x.max(v)));
            }
            s.voiced += row.get_item(voiced + i)?.extract::<usize>()?;
            s.frames += row.get_item(frames + i)?.extract::<usize>()?;
            s.clip += row.get_item(clip + i)?.extract::<usize>()?;
            s.gap |= row.get_item(gap + i)?.is_truthy()?;
            s.loss |= row.get_item(loss + i)?.is_truthy()?;
            s.active += row.get_item(active + i)?.is_truthy()? as usize;
            s.quiet += row.get_item(quiet + i)?.is_truthy()? as usize;
        }
    }
    let out = PyDict::new(py);
    for (name, mut s) in ["a", "b"].into_iter().zip(sides) {
        let data = PyDict::new(py);
        let level = maybe_mid(&mut s.levels);
        let noise = maybe_mid(&mut s.floors);
        data.set_item("level", level)?;
        data.set_item("noise", noise)?;
        data.set_item("loud", maybe_mid(&mut s.loud))?;
        data.set_item("voiced", s.voiced)?;
        data.set_item("frames", s.frames)?;
        data.set_item("clip", s.clip)?;
        data.set_item("gap", s.gap)?;
        data.set_item("loss", s.loss)?;
        data.set_item("act", s.active)?;
        data.set_item("quiet", s.quiet)?;
        data.set_item("on", s.on)?;
        data.set_item("off", s.off)?;
        data.set_item("n", count)?;
        data.set_item("snr", level.zip(noise).map(|(v, f)| v - f))?;
        out.set_item(name, data)?;
    }
    Ok(out)
}

fn spread(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let p = values.len() / 10;
    values[values.len() - 1 - p] - values[p]
}

// Repeated drop-outs or compressed dynamics are meaningful only on comparable
// windows. Constant differences in microphone gain carry no penalty.
#[pyfunction]
pub fn processing(rows: Vec<Option<(f64, f64, bool, bool)>>) -> [(bool, bool, f64); 2] {
    let mut pairs = Vec::new();
    let mut cuts = [0; 2];
    let mut audible = [0; 2];
    let mut was = [false; 2];
    let mut compressed = [false; 2];
    for row in rows {
        let Some((a, b, va, vb)) = row else {
            was = [false; 2];
            continue;
        };
        let levels = [a, b];
        let voiced = [va, vb];
        for i in 0..2 {
            let loud = voiced[1 - i] && levels[1 - i] > -55.;
            if loud && levels[i] < -85. && was[i] {
                cuts[i] += 1;
            }
            was[i] = loud && levels[i] > -68.;
            audible[i] += i32::from(was[i]);
        }
        if va && vb && a.min(b) > -68. {
            pairs.push((a, b));
        }
    }
    if pairs.len() >= 10 {
        let dx = spread(pairs.iter().map(|p| p.0).collect());
        let dy = spread(pairs.iter().map(|p| p.1).collect());
        if dx.max(dy) >= 11. && dx.min(dy) >= 1. && dx.min(dy) < 0.45 * dx.max(dy) {
            let mx = pairs.iter().map(|p| p.0).sum::<f64>() / pairs.len() as f64;
            let my = pairs.iter().map(|p| p.1).sum::<f64>() / pairs.len() as f64;
            let (mut xx, mut yy, mut xy) = (0., 0., 0.);
            for (a, b) in pairs {
                xx += (a - mx) * (a - mx);
                yy += (b - my) * (b - my);
                xy += (a - mx) * (b - my);
            }
            if xy > 0.8 * (xx * yy).sqrt() {
                compressed[usize::from(dy < dx)] = true;
            }
        }
    }
    std::array::from_fn(|i| {
        let gated = cuts[i] >= 2 && audible[i] >= 4;
        let penalty = if gated {
            5.
        } else if compressed[i] {
            3.
        } else {
            0.
        };
        (compressed[i], gated, penalty)
    })
}
