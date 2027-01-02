//! CPU recognition. The per-turn worker owns the live session and never calls
//! Python. At most one packet is outstanding. A file pass can preempt previews
//! without waiting for a recognizer lock or retaining audio across turns.
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use tinyasr::{lid, Event, Models, Options, Session, Transcription, Word, DEFAULT_BEAM};

type Reading = (String, f32);

fn append(text: &mut String, words: Vec<Word>) {
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
}

#[derive(Default)]
struct Caption {
    text: String,
    committed: usize,
}

impl Caption {
    fn apply(&mut self, event: Event) {
        match event {
            Event::Commit(words) => {
                self.text.truncate(self.committed);
                append(&mut self.text, words);
                self.committed = self.text.len();
            }
            Event::Replace(words) => {
                self.text.clear();
                append(&mut self.text, words);
                self.committed = self.text.len();
            }
            Event::Partial { open, tail } => {
                // The first revised word can be a continuation of the last
                // committed one. Respect its join flag across that boundary.
                self.text.truncate(self.committed);
                append(&mut self.text, open);
                append(&mut self.text, tail);
            }
            Event::Eou { .. } => {} // Local STAFF owns turn boundaries.
        }
    }
}

fn pcm(audio: PyReadonlyArray1<'_, f32>) -> PyResult<Vec<f32>> {
    let data = audio.as_slice()?;
    if data.len() > 120 * 16000 || data.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("invalid 16 kHz input"));
    }
    Ok(data.to_vec())
}

#[pyclass(frozen)]
pub struct TinyLid(lid::Model);

#[pymethods]
impl TinyLid {
    #[new]
    #[pyo3(signature = (path, vad, threads=1))]
    fn new(py: Python<'_>, path: PathBuf, vad: PathBuf, threads: usize) -> PyResult<Self> {
        py.allow_threads(move || {
            let bytes = std::fs::read(path)?;
            let mut model = lid::Model::from_bytes(&bytes).map_err(PyValueError::new_err)?;
            model.set_threads(threads.clamp(1, 3));
            model
                .set_vad(&std::fs::read(vad)?)
                .map_err(PyValueError::new_err)?;
            Ok(Self(model))
        })
    }

    /// Reuse the same VAD and fast forward pass as Model::detect. Return a
    /// ranked shortlist for manual selection without decoding several languages.
    fn ranked(
        &self,
        py: Python<'_>,
        audio: PyReadonlyArray1<'_, f32>,
        languages: Vec<String>,
    ) -> PyResult<Vec<Reading>> {
        let data = pcm(audio)?;
        Ok(py.allow_threads(move || {
            let speech = self.0.speech(&data);
            let x = speech.as_deref().unwrap_or(&data);
            if x.is_empty() || languages.is_empty() {
                return Vec::new();
            }
            let codes = languages.iter().map(String::as_str).collect::<Vec<_>>();
            let probs = self.0.predict_parallel(x, lid::Mode::Fast);
            let restricted = self.0.restrict(&probs, &codes);
            let mut rows: Vec<Reading> = Vec::new();
            for (tag, score) in self.0.languages().iter().zip(restricted) {
                let base = tag.split('-').next().unwrap_or(tag);
                if !codes.contains(&base) || !score.is_finite() || score <= 0.0 {
                    continue;
                }
                // A language with multiple writing systems gets one menu item.
                if let Some(row) = rows.iter_mut().find(|r| r.0 == base) {
                    row.1 = row.1.max(score);
                } else {
                    rows.push((base.to_owned(), score));
                }
            }
            rows.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            rows.truncate(8);
            rows
        }))
    }

    fn detect(
        &self,
        py: Python<'_>,
        audio: PyReadonlyArray1<'_, f32>,
        languages: Vec<String>,
    ) -> PyResult<Option<Reading>> {
        let data = pcm(audio)?;
        Ok(py.allow_threads(move || {
            let codes = languages.iter().map(String::as_str).collect::<Vec<_>>();
            self.0.detect(&data, &codes)
        }))
    }
}

#[pyclass(frozen)]
pub struct TinyModel(Arc<Models>);

#[pymethods]
impl TinyModel {
    #[new]
    fn new(py: Python<'_>, path: PathBuf, vad: PathBuf, threads: usize) -> PyResult<Self> {
        py.allow_threads(move || {
            let mut models = Models::load_file(path, vad).map_err(PyValueError::new_err)?;
            models.set_threads(threads.clamp(1, 4));
            Ok(Self(Arc::new(models)))
        })
    }

    fn languages(&self) -> Vec<String> {
        self.0.langs().into_iter().map(String::from).collect()
    }

    fn recognize(
        &self,
        py: Python<'_>,
        audio: PyReadonlyArray1<'_, f32>,
        lang: String,
        hints: Vec<String>,
    ) -> PyResult<Reading> {
        let data = pcm(audio)?;
        py.allow_threads(move || {
            let mut pass =
                Transcription::new(&self.0, &lang, DEFAULT_BEAM).map_err(PyValueError::new_err)?;
            if !hints.is_empty() {
                pass.set_context_phrases(&hints.iter().map(String::as_str).collect::<Vec<_>>(), 0.);
            }
            pass.push(&data);
            pass.finish();
            let mut text = String::new();
            for part in pass.by_ref() {
                append(&mut text, part);
            }
            Ok((text, pass.text_score()))
        })
    }

    fn stream(&self, lang: String, hints: Vec<String>) -> PyResult<TinyStream> {
        let models = Arc::clone(&self.0);
        let (send, input) = mpsc::sync_channel::<Vec<f32>>(1);
        let (output, receive) = mpsc::sync_channel::<Reading>(1);
        std::thread::Builder::new()
            .name("tiny-caption".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let opts = Options {
                    low_cpu: false,
                    beam: DEFAULT_BEAM,
                    ..Options::default()
                };
                let Ok(mut session) = Session::new(&models, &lang, opts) else {
                    return;
                };
                if !hints.is_empty() {
                    session.set_context_phrases(
                        &hints.iter().map(String::as_str).collect::<Vec<_>>(),
                        0.,
                    );
                }
                let mut caption = Caption::default();
                while let Ok(chunk) = input.recv() {
                    for event in session.push(&chunk) {
                        caption.apply(event);
                    }
                    if output
                        .send((caption.text.clone(), session.text_score()))
                        .is_err()
                    {
                        break;
                    }
                }
                // Never force a streaming finish on noise. The verified full pass
                // uses the exact final mic window, including any restored tail.
            })?;
        Ok(TinyStream {
            send,
            receive: Mutex::new(receive),
            pending: false,
        })
    }
}

#[pyclass]
pub struct TinyStream {
    send: mpsc::SyncSender<Vec<f32>>,
    receive: Mutex<mpsc::Receiver<Reading>>,
    pending: bool,
}

#[pymethods]
impl TinyStream {
    fn submit(&mut self, audio: PyReadonlyArray1<'_, f32>) -> PyResult<bool> {
        if self.pending {
            return Ok(false);
        }
        let data = pcm(audio)?;
        self.send
            .try_send(data)
            .map_err(|_| PyRuntimeError::new_err("caption worker ended"))?;
        self.pending = true;
        Ok(true)
    }

    fn poll(&mut self) -> PyResult<Option<Reading>> {
        let out = self
            .receive
            .get_mut()
            .map_err(|_| PyRuntimeError::new_err("caption worker unavailable"))?;
        match out.try_recv() {
            Ok(value) => {
                self.pending = false;
                Ok(Some(value))
            }
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(PyRuntimeError::new_err("caption worker ended"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, join: bool) -> Word {
        Word {
            text: text.into(),
            start: 0.0,
            end: 0.5,
            join,
        }
    }

    #[test]
    fn caption_revises_only_the_open_suffix_and_keeps_join_flags() {
        let mut line = Caption::default();
        line.apply(Event::Commit(vec![word("今", false)]));
        line.apply(Event::Partial {
            open: vec![word("天", true)],
            tail: vec![word("一", true)],
        });
        assert_eq!(line.text, "今天一");
        line.apply(Event::Partial {
            open: vec![],
            tail: vec![word("晚", true)],
        });
        assert_eq!(line.text, "今晚");
        line.apply(Event::Commit(vec![word("日", true)]));
        assert_eq!(line.text, "今日");
        line.apply(Event::Replace(vec![word("Good", false)]));
        line.apply(Event::Partial {
            open: vec![word("day", false)],
            tail: vec![word("!", true)],
        });
        assert_eq!(line.text, "Good day!");
    }
}
