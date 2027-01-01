//! Incremental speech segmentation of the paired input. The Python channel owns
//! cursor resets, gap handling and publication. Keep only the current bounded run.
//! Rows reference the original capture blocks, never a second copy of the PCM.
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

struct Frame {
    seq: i64,
    time: f64,
    db: f64,
    row: Py<PyTuple>,
}

impl Frame {
    fn parse(item: Bound<'_, PyAny>) -> PyResult<Self> {
        let row = item.downcast_into::<PyTuple>()?;
        if row.len() != 4 {
            return Err(PyValueError::new_err("expected a capture row"));
        }
        Ok(Self {
            seq: row.get_item(0)?.extract()?,
            time: row.get_item(1)?.extract()?,
            db: row.get_item(3)?.extract()?,
            row: row.unbind(),
        })
    }
}

fn range(frames: &[Frame]) -> (f64, f64) {
    frames
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), f| {
            (lo.min(f.db), hi.max(f.db))
        })
}

fn voiced(frames: &[Frame], gate: f64) -> usize {
    frames.iter().filter(|r| r.db >= gate).count()
}

fn consecutive(frames: &[Frame], gate: f64) -> bool {
    frames
        .windows(2)
        .any(|p| p[0].db >= gate && p[1].db >= gate)
}

fn noise_only(frames: &[Frame], gate: f64) -> bool {
    if frames.len() != 32
        || frames[31].seq - frames[0].seq != 31
        || range(frames).1 > -32.
        || consecutive(frames, gate)
    {
        return false;
    }
    let n = voiced(frames, gate);
    if !(5..=10).contains(&n) {
        return false;
    }
    let (lo, hi) = range(frames);
    let peaks = frames
        .iter()
        .filter(|f| f.db >= gate)
        .map(|f| f.db)
        .fold(hi, f64::min);
    let lows = frames
        .iter()
        .filter(|f| f.db < gate)
        .map(|f| f.db)
        .fold(lo, f64::max);
    hi - peaks < 3. && lows - lo < 3. && peaks - lows >= 8.
}

fn noise_end(frames: &[Frame], gate: f64, minimum: usize) -> bool {
    let n = frames.len();
    if n < 20 + minimum || n % 4 != 0 {
        return false;
    }
    let tail = &frames[n - 20..];
    let (lo, peak) = range(tail);
    if peak > -32. || tail[19].seq - tail[0].seq != 19 {
        return false;
    }
    if peak - lo > 3. && (voiced(tail, gate) > 6 || consecutive(tail, gate)) {
        return false;
    }
    voiced(&frames[n.saturating_sub(68)..n - 20], gate.max(peak + 14.)) >= minimum
}

fn segment(py: Python<'_>, kind: &str, frames: &[Frame]) -> PyResult<Py<PyDict>> {
    let first = &frames[0];
    let last = &frames[frames.len() - 1];
    let blocks = PyList::empty(py);
    for frame in frames {
        blocks.append(frame.row.bind(py).get_item(2)?)?;
    }
    let seg = PyDict::new(py);
    seg.set_item("kind", kind)?;
    seg.set_item("seq0", first.seq)?;
    seg.set_item("seq1", last.seq)?;
    seg.set_item("t0", first.time)?;
    seg.set_item("t1", last.time)?;
    seg.set_item("blocks", blocks)?;
    Ok(seg.unbind())
}

type State = (i64, i64, f64, usize, usize);
type Limits = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    f64,
    f64,
    f64,
    f64,
);

#[pyclass]
#[derive(Default)]
pub struct AuxRun {
    frames: Vec<Frame>,
}

#[pymethods]
impl AuxRun {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn __len__(&self) -> usize {
        self.frames.len()
    }

    // Python still inspects the first/last rows or retires a prefix on a switch.
    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<Py<PyTuple>> {
        let i = if index < 0 {
            self.frames.len() as isize + index
        } else {
            index
        };
        self.frames
            .get(i as usize)
            .map(|f| f.row.clone_ref(py))
            .ok_or_else(|| PyIndexError::new_err("paired input run"))
    }

    fn scan(
        &mut self,
        py: Python<'_>,
        ring: &Bound<'_, PyList>,
        state: State,
        limits: Limits,
        isolated: bool,
    ) -> PyResult<(State, Option<Py<PyDict>>)> {
        let (old_cur, old_seen, mut floor, mut quiet, mut prev) = state;
        let (min, cap, bridge, hang, hold_hang, overlap, partial, gap, floor_min, rel, ceiling) =
            limits;
        if ring.is_empty() || min == 0 || cap == 0 || partial == 0 || overlap >= cap {
            return Err(PyValueError::new_err("invalid paired scan limits"));
        }
        let first: i64 = ring.get_item(0)?.get_item(0)?.extract()?;
        let seen = if old_seen <= 0 {
            first.saturating_sub(1)
        } else {
            old_seen
        };
        let mut cur = if old_cur <= 0 { first } else { old_cur };
        // Parse only the unseen suffix. Walk backwards on the bounded snapshot,
        // then feed it in capture order, one final per call even after a backlog.
        let mut fresh = Vec::new();
        for item in ring.iter().rev() {
            let seq: i64 = item.get_item(0)?.extract()?;
            if seq <= seen {
                break;
            }
            fresh.push(Frame::parse(item)?);
        }
        let mut last_seen = old_seen.max(seen);
        let mut gate = floor_min.max(floor + rel);
        let run = &mut self.frames;
        let minimum = min.max(8);
        let mut capped = false;
        let mut complete = false;
        for f in fresh.into_iter().rev() {
            let seq = f.seq;
            last_seen = seq;
            if seq < cur {
                continue;
            }
            if run.last().is_some_and(|r| f.time - r.time > gap) {
                if voiced(run, gate) >= min {
                    // Do not consume the first frame following a capture gap.
                    complete = true;
                    break;
                }
                run.clear();
                quiet = 0;
            }
            let varying = isolated && run.len() >= minimum && {
                let (lo, hi) = range(&run[run.len().saturating_sub(24)..]);
                hi - lo >= 6.
            };
            let db = f.db;
            if db < floor + 1. {
                floor += 0.02 * (db - floor);
            } else if !varying && floor + rel < db && db < ceiling {
                floor += 0.005 * (db - floor);
            }
            floor = floor.max(floor_min);
            gate = floor_min.max(floor + rel);
            let hold = isolated && run.len() >= 20 && gate <= -43. && {
                let (lo, hi) = range(&run[..20]);
                hi - lo >= 8.
            };
            if db >= gate - if hold { 2. } else { 0. } {
                run.push(f);
                quiet = 0;
                if run.len() >= cap {
                    capped = true;
                    complete = true;
                    break;
                }
            } else {
                if run.is_empty() {
                    cur = seq + 1;
                    continue;
                }
                quiet += 1;
                let end = if hold { hang.max(hold_hang) } else { hang };
                if quiet <= bridge || (hold && quiet < end) {
                    run.push(f);
                } else if quiet >= end {
                    if hold && end > bridge + 1 {
                        run.truncate(run.len().saturating_sub(end - 1 - bridge));
                    }
                    if voiced(run, gate) >= min {
                        complete = true;
                        break;
                    }
                    run.clear();
                    quiet = 0;
                    cur = seq + 1;
                }
            }
            if noise_only(run, gate) {
                run.drain(..24);
                cur = run[0].seq;
                prev = 0;
            }
            if run.last().is_some_and(|r| r.seq == seq) && noise_end(run, gate, minimum) {
                complete = true;
                break;
            }
        }
        if complete {
            // A quiet bridge may have extended beyond the nominal maximum.
            let count = if capped { cap } else { run.len() };
            let keep = if capped { overlap } else { 0 };
            let end = run[count - 1].seq;
            let seg = segment(py, "final", &run[..count])?;
            run.truncate(count);
            run.drain(..count - keep);
            return Ok((
                (old_cur.max(end + 1), old_seen.max(end), floor, 0, 0),
                Some(seg),
            ));
        }
        let count = voiced(run, gate);
        let out = if count >= min && count.saturating_sub(prev) >= partial {
            prev = count;
            Some(segment(py, "partial", run)?)
        } else {
            None
        };
        Ok(((old_cur.max(cur), last_seen, floor, quiet, prev), out))
    }
}
