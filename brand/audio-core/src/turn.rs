//! One utterance. Capture owns the arrays. Keep their identities, allocate PCM
//! only for the interval consumed by a decoder, never lend a mutable live window.
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyIterator, PyList, PySlice, PyTuple};

const BLOCK: usize = 512;

struct Frame {
    block: Py<PyAny>,
    stamp: u64,
}

// The scheduler bounds the turn, including lead-in and any pending split.
// A stamp identifies the entire prefix ending at a frame, within this buffer.
#[derive(Default)]
#[pyclass(sequence)]
pub struct TurnBuffer {
    frames: Vec<Frame>,
    counter: u64,
}

impl Frame {
    fn samples<T>(&self, py: Python<'_>, f: impl FnOnce(&[f32]) -> T) -> Option<T> {
        let a = self.block.bind(py).downcast::<PyArray1<f32>>().ok()?;
        let view = a.try_readonly().ok()?;
        let samples = view.as_slice().ok()?;
        (samples.len() == BLOCK).then(|| f(samples))
    }
}

// Reproduce the float32 reduction order of mean(block ** 2). In particular,
// ties in a quiet region must keep the first block, not shift a split.
fn sum128(x: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    for group in x.chunks_exact(8) {
        for i in 0..8 {
            lanes[i] += group[i] * group[i];
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

fn rms(x: &[f32]) -> f64 {
    let a = sum128(&x[..128]) + sum128(&x[128..256]);
    let b = sum128(&x[256..384]) + sum128(&x[384..]);
    ((a + b) / BLOCK as f32).sqrt() as f64
}

impl TurnBuffer {
    fn index(&self, i: isize) -> PyResult<usize> {
        let n = self.frames.len() as isize;
        let i = if i < 0 { n + i } else { i };
        if i < 0 || i >= n {
            return Err(PyIndexError::new_err("turn frame index"));
        }
        Ok(i as usize)
    }
}

#[pymethods]
impl TurnBuffer {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn __len__(&self) -> usize {
        self.frames.len()
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyTuple::new(py, self.frames.iter().map(|f| f.block.bind(py)))?.try_iter()
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(slice) = key.downcast::<PySlice>() {
            let indices = slice.indices(self.frames.len() as isize)?;
            let mut i = indices.start;
            let out = PyList::new(
                py,
                (0..indices.slicelength).map(|_| {
                    let block = self.frames[i as usize].block.bind(py);
                    i = i.saturating_add(indices.step);
                    block
                }),
            )?;
            return Ok(out.into_any().unbind());
        }
        let i = self.index(key.extract()?)?;
        Ok(self.frames[i].block.clone_ref(py))
    }

    fn __setitem__(&mut self, py: Python<'_>, key: isize, block: Py<PyAny>) -> PyResult<()> {
        let i = self.index(key)?;
        if !self.frames[i].block.is(block.bind(py)) {
            self.frames[i].block = block;
            for frame in &mut self.frames[i..] {
                self.counter = self.counter.wrapping_add(1);
                frame.stamp = self.counter;
            }
        }
        Ok(())
    }

    // Splits only remove a suffix. A preview ending before the cut stays valid.
    fn __delitem__(&mut self, key: &Bound<'_, PySlice>) -> PyResult<()> {
        let n = self.frames.len() as isize;
        let s = key.indices(n)?;
        if s.step != 1 || s.stop != n {
            return Err(PyValueError::new_err("expected a tail slice"));
        }
        self.frames.truncate(s.start as usize);
        Ok(())
    }

    fn append(&mut self, block: Py<PyAny>) {
        self.counter = self.counter.wrapping_add(1);
        self.frames.push(Frame {
            block,
            stamp: self.counter,
        });
    }

    fn extend(&mut self, blocks: &Bound<'_, PyAny>) -> PyResult<()> {
        for item in blocks.try_iter()? {
            self.append(item?.unbind());
        }
        Ok(())
    }

    fn clear(&mut self) {
        // Keep the counter across turns, never keep the frame references.
        self.frames.clear();
    }

    fn stamp(&self, end: usize) -> Option<u64> {
        self.frames.get(end.checked_sub(1)?).map(|f| f.stamp)
    }

    fn window<'py>(
        &self,
        py: Python<'py>,
        begin: usize,
        end: usize,
    ) -> Option<Bound<'py, PyArray1<f32>>> {
        let frames = self.frames.get(begin..end)?;
        let mut pcm = Vec::with_capacity(frames.len().checked_mul(BLOCK)?);
        for frame in frames {
            frame.samples(py, |x| pcm.extend_from_slice(x))?;
        }
        Some(PyArray1::from_vec(py, pcm))
    }

    // Use the median for ASR chunks and the proposed block for speaker cuts.
    // Invalid, legacy and nonstandard blocks go back to the reference function.
    fn cut(
        &self,
        py: Python<'_>,
        at: usize,
        span: usize,
        factor: f64,
        median: bool,
    ) -> Option<usize> {
        let n = self.frames.len();
        if n < 3 || at == 0 || at >= n {
            return Some(at);
        }
        let lo = at.saturating_sub(span).max(1);
        let hi = at.saturating_add(span).min(n - 1);
        if lo >= hi || (median && hi - lo < 3) {
            return Some(at);
        }
        let mut levels = Vec::with_capacity(hi - lo);
        let mut best = at;
        let mut low = f64::INFINITY;
        for i in lo..hi {
            let level = self.frames[i].samples(py, rms)?;
            if !level.is_finite() {
                return None;
            }
            if level < low {
                low = level;
                best = i;
            }
            levels.push(level);
        }
        let base = if median {
            crate::physical::median(levels)
        } else if at < hi {
            levels[at - lo]
        } else {
            self.frames[at].samples(py, rms)?
        };
        Some(if base > 0. && low < base * factor {
            best
        } else {
            at
        })
    }
}
