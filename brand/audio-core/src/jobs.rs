//! Translation priorities. The Python Condition still serializes admission with
//! session epoch/revision validation. No copies of the recognized text.
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use std::collections::VecDeque;

#[derive(FromPyObject, PartialEq)]
enum Id {
    Text(String),
    Number(i64),
}

struct Job {
    order: u64,
    id: Option<Id>,
    kind: String,
    payload: Py<PyAny>,
}

#[pyclass]
#[derive(Default)]
pub struct TranslationJobs {
    jobs: VecDeque<Job>,
}

#[pymethods]
impl TranslationJobs {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn __len__(&self) -> usize {
        self.jobs.len()
    }

    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<(u64, String, Py<PyAny>)> {
        let i = if index < 0 {
            self.jobs.len() as isize + index
        } else {
            index
        };
        let job = self
            .jobs
            .get(i as usize)
            .ok_or_else(|| PyIndexError::new_err("translation job"))?;
        Ok((job.order, job.kind.clone(), job.payload.clone_ref(py)))
    }

    fn submit(&mut self, order: u64, kind: String, payload: Py<PyAny>, id: Option<Id>) {
        let final_job = kind == "final";
        if id.is_some() && (final_job || kind == "draft") {
            self.jobs.retain(|j| {
                j.id != id || !(j.kind == "draft" || (final_job && j.kind == "segment"))
            });
        }
        self.jobs.push_back(Job {
            order,
            id,
            kind,
            payload,
        });
    }

    fn take(&mut self) -> PyResult<Py<PyAny>> {
        let mut best = 0;
        let mut segment = false;
        for (i, j) in self.jobs.iter().enumerate() {
            if j.kind == "final" {
                best = i;
                break;
            }
            if j.kind == "segment" && !segment {
                best = i;
                segment = true;
            }
        }
        self.jobs
            .remove(best)
            .map(|j| j.payload)
            .ok_or_else(|| PyIndexError::new_err("empty translation queue"))
    }

    fn urgent(&self) -> bool {
        self.jobs
            .iter()
            .any(|j| j.kind == "final" || j.kind == "segment")
    }
}
