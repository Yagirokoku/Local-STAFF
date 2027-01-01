//! Multiple capture producers, one consumer per channel. Items are references
//! to complete PCM packets, including side, generation and the None sentinel.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyString, PyTuple};
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

pyo3::import_exception!(queue, Empty);

#[derive(Default)]
struct State {
    packets: VecDeque<Py<PyAny>>,
    removed: u64,
}

impl State {
    fn take(&mut self) -> Option<Py<PyAny>> {
        let pkt = self.packets.pop_front()?;
        self.removed = self.removed.wrapping_add(1);
        Some(pkt)
    }

    fn drain(&mut self, count: usize) -> Vec<Py<PyAny>> {
        self.removed = self.removed.wrapping_add(count as u64);
        self.packets.drain(..count).collect()
    }
}

#[pyclass(frozen)]
#[derive(Default)]
pub struct FrameQueue {
    state: Mutex<State>,
    ready: Condvar,
}

#[pymethods]
impl FrameQueue {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn put_nowait(&self, item: Py<PyAny>) {
        self.state.lock().unwrap().packets.push_back(item);
        self.ready.notify_one();
    }

    #[pyo3(signature = (item, block=true, timeout=None))]
    fn put(&self, item: Py<PyAny>, block: bool, timeout: Option<f64>) {
        let _ = (block, timeout); // No producer backpressure. Consumer trims at a gap boundary.
        self.put_nowait(item);
    }

    fn get_nowait(&self) -> PyResult<Py<PyAny>> {
        let item = self.state.lock().unwrap().take();
        item.ok_or_else(|| Empty::new_err(()))
    }

    #[pyo3(signature = (block=true, timeout=None))]
    fn get(&self, py: Python<'_>, block: bool, timeout: Option<f64>) -> PyResult<Py<PyAny>> {
        if !block {
            return self.get_nowait();
        }
        let timeout = timeout
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(|_| PyValueError::new_err("invalid queue timeout"))?;
        let item = self.state.lock().unwrap().take();
        if let Some(item) = item {
            return Ok(item);
        }
        // Recheck the predicate under the lock after releasing the GIL.
        // Never reacquire the GIL with the queue mutex held.
        let item = py.allow_threads(|| {
            let q = self.state.lock().unwrap();
            let mut guard = if let Some(d) = timeout {
                self.ready
                    .wait_timeout_while(q, d, |s| s.packets.is_empty())
                    .unwrap()
                    .0
            } else {
                self.ready.wait_while(q, |s| s.packets.is_empty()).unwrap()
            };
            guard.take()
        });
        item.ok_or_else(|| Empty::new_err(()))
    }

    fn qsize(&self) -> usize {
        self.state.lock().unwrap().packets.len()
    }
    fn empty(&self) -> bool {
        self.qsize() == 0
    }
    fn peek(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.state
            .lock()
            .unwrap()
            .packets
            .front()
            .map(|h| h.clone_ref(py))
    }

    #[getter]
    fn queue(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.state
            .lock()
            .unwrap()
            .packets
            .iter()
            .map(|v| v.clone_ref(py))
            .collect()
    }

    fn trim_to(&self, count: usize) -> usize {
        // Release discarded Python objects outside the lock (possible destructors).
        let old = {
            let mut q = self.state.lock().unwrap();
            let n = q.packets.len().saturating_sub(count);
            q.drain(n)
        };
        old.len()
    }

    // Same predicate as Channel._q_route_keep, for normal capture packets.
    // Only read exact builtins under the lock. No Python predicates, allocation
    // of a queue snapshot or decref of the removed packets under this lock.
    // An unfamiliar row returns None without changing the queue.
    fn route_prefix(
        &self,
        py: Python<'_>,
        side: &str,
        generation: i64,
        switched: f64,
        remove: bool,
    ) -> Option<(Option<f64>, usize)> {
        let mut q = self.state.lock().unwrap();
        let mut first = None;
        let mut old = 0;
        let limit = if remove { 128 } else { usize::MAX };
        for packet in q.packets.iter().take(limit) {
            let obj = packet.bind(py);
            if obj.is_none() {
                break;
            }
            let row = obj.downcast_exact::<PyTuple>().ok()?;
            if row.len() != 5 {
                return None;
            }
            let src = row.get_item(2).ok()?;
            if src.downcast_exact::<PyString>().ok()?.to_str().ok()? == side {
                let t = row.get_item(0).ok()?;
                let g = row.get_item(4).ok()?;
                let time = t.downcast_exact::<PyFloat>().ok()?.value();
                let gen = g.downcast_exact::<PyInt>().ok()?.extract::<i64>().ok()?;
                if gen == generation || time >= switched {
                    first = Some(time);
                    break;
                }
            }
            old += 1;
        }
        if !remove || old == 0 {
            return Some((first, 0));
        }
        let discarded = q.drain(old);
        drop(q);
        Some((first, discarded.len()))
    }

    #[pyo3(signature = (is_old, limit=128))]
    fn drain_prefix(
        &self,
        py: Python<'_>,
        is_old: &Bound<'_, PyAny>,
        limit: isize,
    ) -> PyResult<Vec<Py<PyAny>>> {
        // A predicate may run Python and allow the producer to append. Commit the
        // prefix only if no other consumer has advanced the head in the meantime.
        let (stamp, heads) = {
            let q = self.state.lock().unwrap();
            let heads = q
                .packets
                .iter()
                .take(limit.max(1) as usize)
                .map(|v| v.clone_ref(py))
                .collect::<Vec<_>>();
            (q.removed, heads)
        };
        let mut n = 0;
        for item in heads {
            if !is_old.call1((item,))?.is_truthy()? {
                break;
            }
            n += 1;
        }
        let mut q = self.state.lock().unwrap();
        if stamp != q.removed {
            return Ok(Vec::new());
        }
        Ok(q.drain(n))
    }
}
