"""Offline TinyASR with independent per-turn streams and a fixed dialogue pair."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import threading
from typing import NamedTuple

import numpy as np

from . import model_trust
from .audio_core import core
from .tiny_languages import CUSTOMER_ORDER, DECODER, LANGUAGES, PACK, valid_customer_order

SR = 16000
MODEL_ID = "asr_tiny"
AUTO_MIN = .82
FIRST_WORD_MIN = .68
FILTERED_WORD_MIN = .75
WORD_MIN = .52
PAIR_MIN = .035
LID_SAMPLES = 7 * SR
LID_CONTEXT = int(2.4 * SR)

def customer_weights(order=None):
    """Snapshot a permutation once per Start. Never trust scores from the UI."""
    if not valid_customer_order(order):
        order = CUSTOMER_ORDER
    last = len(order) - 1
    # A continuous, bounded preference. Even the last row retains full eligibility.
    return {code: 1. + 2.5 * (last - i) / (last + 3 * i) for i, code in enumerate(order)}

def _rank_support(view, weights):
    """Leave unreported probability mass neutral. Only used for an abstention."""
    code, prob = view[0]
    total = 1. + sum(p * (weights.get(c, 1.) - 1.) for c, p in view)
    return prob * weights.get(code, 1.) / total

class MicEvidence(NamedTuple):
    """Another capture of the same interval, valid only for the current decode."""
    language: str | None
    pcm: np.ndarray
    opening: bool
    verify_tail: bool = False

def available():
    return (core is not None and all(hasattr(core, x) for x in ("TinyLid", "TinyModel", "TinyStream"))
            and hasattr(core.TinyLid, "ranked"))

def _audio(x):
    return np.ascontiguousarray(x, dtype=np.float32)

def load_detector(store, threads):
    """Read the same pinned TinyLID and VAD files for either speech engine."""
    if not available():
        raise RuntimeError("TinyLID requires the current Local STAFF audio extension")
    store = store or model_trust.models()
    directory = store.path(MODEL_ID).parent
    store.verify(MODEL_ID, directory, directory=True)
    return core.TinyLid(directory / "tinylid.bin", directory / "silero_vad.onnx",
                        max(1, min(int(threads or 1), 3)))

class TinyASR:
    """TinyLID supplies language evidence, TinyASR supplies independent token evidence."""

    device = "cpu"
    compute_type = "TinyASR INT4"
    pinned = True
    hybrid_enabled = cpu_hybrid = False
    streaming_correction = True

    def __init__(self, threads, *, store=None):
        if not available():
            raise RuntimeError("TinyASR requires the current Local STAFF audio extension")
        self.store = store or model_trust.models()
        self.model_dir = self.store.path(MODEL_ID).parent
        self.vad = self.model_dir / "silero_vad.onnx"
        self.threads = max(1, min(int(threads or 1), 4))
        self._lid = load_detector(self.store, self.threads)
        self.lock = threading.Lock()
        self._cache_guard = threading.Lock()
        self._cache = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tiny-prepare")
        self._closed = False
        self._last = threading.local()
        self.dialog_languages = ()
        self.customer_weights = customer_weights()
        self.english_hints = {}
        self.cur_words = ()

    def shutdown(self):
        self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)
        with self.lock, self._cache_guard:
            self._cache.clear()
            self._lid = None
            counter = getattr(self, "_cpu_counter", None)
            if counter is not None:
                counter.close()
                self._cpu_counter = None

    def _model(self, code):
        filename = PACK[code]
        with self._cache_guard:
            if self._closed:
                raise RuntimeError("TinyASR has been unloaded")
            if filename not in self._cache:
                # A client may choose a new language long after the initial load.
                # Recheck file identity before every lazy open.
                self.store.verify(MODEL_ID, self.model_dir, directory=True)
                model = core.TinyModel(self.model_dir / filename, self.vad, self.threads)
                if DECODER.get(code, code) not in model.languages():
                    raise ValueError("Unexpected TinyASR language pack")
                self._cache[filename] = model
                if len(self._cache) > 2:
                    self._cache.popitem(last=False)
            self._cache.move_to_end(filename)
            return self._cache[filename]

    def prepare(self, *codes):
        for code in dict.fromkeys(codes):
            if code in PACK:
                self._model(code)

    def hints(self, code):
        terms = self.english_hints.get(code, self.english_hints.get("en", ()))
        return list(dict.fromkeys(w for w in (*terms, *(self.cur_words or ())) if w))[:64]

    def detect(self, audio, allow=None):
        candidates = tuple(dict.fromkeys(c for c in (allow or LANGUAGES) if c in PACK))
        if self._closed or not candidates or len(audio) < SR // 5:
            return None, 0.
        res = self._lid.detect(_audio(audio[:LID_SAMPLES]), list(candidates))
        if res:
            code = res[0].split("-")[0]
            if code in candidates:
                return code, float(res[1])
        return None, 0.

    def suggestions(self):
        """Only language codes leave the recognition worker. No audio or scores."""
        return getattr(self._last, "suggestions", ())

    def _shortlist(self, staff, *views):
        # Average matching candidates from the existing first-turn reads. Do not
        # manufacture three choices when the remaining evidence is negligible.
        scores = {}
        for view in views:
            for code, score in view:
                if code != staff and code in PACK and 0. < score <= 1.:
                    scores[code] = scores.get(code, 0.) + score / len(views)
        weights = getattr(self, "customer_weights", {})
        # A lighter preference in the visual suggestions. Never suggest a language
        # with no acoustic evidence just because it is at the top of the menu.
        ranked = sorted(scores, key=lambda c: scores[c] * weights.get(c, 1.) ** .20, reverse=True)
        return tuple(k for k in ranked if scores[k] >= .02)[:3]

    @staticmethod
    def _level(audio):
        # Keep the signal submitted to the speech decoder untouched.
        x = audio - audio.mean()
        return np.clip(x * (.08 / max(float(x.std()), .007)), -.99, .99)

    @staticmethod
    def _smooth(audio):
        return np.convolve(audio, np.full(4, .25, dtype=np.float32), "same")

    def identify(self, audio, pair, *, preview=False, voiced_seconds=0.):
        """Never lock a language on a provisional transcript or on a staff greeting."""
        staff, client = pair
        if not preview:
            self._last.suggestions = ()
            self._last.filtered_only = False
            self._last.ranked_opening = False
        if client:
            code, prob = self.detect(audio, pair)
            # On a quiet reply, verify a weak role assignment inside the
            # locked pair only. No extra ASR pass and no work on live drafts.
            if (not preview and staff != client and code and PAIR_MIN <= prob < .50
                    and len(audio) >= 1.5 * SR):
                normalized = self._level(_audio(audio[:LID_SAMPLES]))
                alt, score = self.detect(normalized, pair)
                if alt and alt != code and score >= .50:
                    check, support = self.detect(self._smooth(normalized), pair)
                    if check == alt and support >= .30:
                        return alt, score
            return code, prob
        if len(audio) < (int(1.55 * SR) if preview else int(1.45 * SR)):
            return None, 0.
        if preview:
            code, prob = self.detect(audio)
            return (code if prob >= AUTO_MIN else None), prob
        x = _audio(audio[:LID_SAMPLES])
        primary = self._lid.ranked(x, list(LANGUAGES))
        if not primary:
            return None, 0.
        code, prob = primary[0]
        if code == staff:
            return code, prob
        self._last.suggestions = self._shortlist(staff, primary)
        if prob >= .90:
            return code, prob
        # Only the first, undecided turn gets a second acoustic view. Smoothing
        # the LID input reduces high-frequency mic noise. ASR always gets the
        # original audio. The two scores are correlated, so never add them.
        smooth = self._smooth(self._level(x))
        alternate = self._lid.ranked(smooth, list(LANGUAGES))
        if alternate:
            self._last.suggestions = self._shortlist(staff, primary, alternate)
        other, score = alternate[0] if alternate else (None, 0.)
        if code == other and max(prob, score) >= AUTO_MIN and min(prob, score) >= .70:
            return code, max(prob, score)
        if (other and other != staff and score >= AUTO_MIN
                and (other == code or prob < .50)):
            # A noisy mic can hide the language in unfiltered audio. Require
            # independent evidence from the decoder before accepting this case.
            self._last.filtered_only = True
            return other, score
        earlier, early_prob = None, 0.
        if len(audio) >= 3 * SR and code == other and prob >= .50 and score >= .30:
            earlier, early_prob = self.detect(audio[:int(2.4 * SR)])
            if code == earlier and early_prob >= .70:
                return code, early_prob
        # A preference can resolve an undecided opening only. Require the
        # same acoustic leader in both views, a stable score and corroboration
        # from the pre-emphasized view already used for manual suggestions.
        weights = getattr(self, "customer_weights", {})
        # Only accumulated speech can strengthen a consistent reading. Long pauses,
        # packet padding, and repeated calls on the same short clip add no evidence.
        threshold = AUTO_MIN
        if earlier == code and early_prob >= .35:
            seconds = min(voiced_seconds, len(x) / SR)
            threshold -= .14 * min(1., max(0., (seconds - 2.5) / 2.5))
        supported = (weights and len(audio) >= 2.5 * SR and code == other
                     and prob >= .50 and score >= .45 and abs(prob - score) <= .20
                     and (earlier == code or early_prob < .20)
                     and (_rank_support(primary, weights) + _rank_support(alternate, weights))
                     >= 2 * threshold)
        choices = self.suggestions()
        if supported or len(choices) >= 2:
            # Pre-emphasis sometimes recovers consonants masked by low-frequency
            # noise. A different winner gets only the last manual suggestion.
            raw = _audio(audio[:LID_SAMPLES])
            high = self._lid.ranked(raw[1:] - .95 * raw[:-1], list(LANGUAGES))
            if high:
                extra, weight = high[0]
                if supported and extra == code and weight >= .20:
                    self._last.ranked_opening = True
                    # Keep the original evidence for the server's role/lock gates.
                    return code, max(prob, score)
                if (extra in PACK and extra != staff and extra not in choices
                        and .10 <= weight <= 1.):
                    self._last.suggestions = (*choices[:2], extra)
        return None, prob

    def _preview_setup(self, audio, pair):
        code, prob = self.identify(audio, pair, preview=True)
        if (not code or (not pair[1] and code == pair[0])
                or (pair[1] and prob < .20)):
            return None
        model = self._model(code)
        return code, prob, model.stream(DECODER.get(code, code), self.hints(code))

    def preview_setup(self, audio, pair):
        # The capture buffer is reusable. The short LID prefix belongs to the
        # worker until the Future completes. No second pending request per turn.
        return self._pool.submit(self._preview_setup, audio[:LID_SAMPLES].copy(), pair)

    def empty_reason(self):
        return getattr(self._last, "empty", ("", None, 0.))

    def _empty(self, reason, code=None, score=0.):
        self._last.empty = (reason, code, score)
        return "", None, 0.

    def used_other_mic(self):
        return getattr(self._last, "other_mic", False)

    def _check_other_mic(self, pcm, pair, code, confidence, probe):
        """Ask for time-aligned audio only on a weak final decision. Never vote by level alone."""
        candidate = probe(pcm, pair, code, confidence)
        if candidate is None:
            return None
        target, peer, opening, verify_tail = candidate
        if peer.shape != pcm.shape:
            return None
        if not pair[1]:
            # With no fixed pair a second microphone can only rank suggestions.
            # A confident neighbour language must never open a dialog by itself.
            if opening and not target and not code:
                hint, score = self.detect(peer)
                if hint in PACK and hint != pair[0] and .90 <= score <= 1.:
                    self._last.suggestions = tuple(dict.fromkeys((hint, *self.suggestions())))[:3]
            return None
        if (target not in pair or (confidence >= .60 and not verify_tail)
                or (opening and (target != pair[1] or confidence >= .35))
                or (not opening and code == target and confidence >= PAIR_MIN)):
            return None
        other, score = self.detect(peer, pair)
        threshold = AUTO_MIN if opening or verify_tail else .70
        if other != target or not threshold <= score <= 1.:
            return None
        if opening:
            # No calibrated positions yet. The first mic must also hear the
            # customer's language at the start, before any competing speech.
            early, strength = self.detect(pcm[:LID_CONTEXT], pair)
            if early != target or not PAIR_MIN <= strength <= 1.:
                return None
        if verify_tail:
            # The original mic must confirm the language independently at
            # the end. A loud background voice on the other input cannot win.
            if len(pcm) < LID_SAMPLES + LID_CONTEXT:
                return None
            tail, strength = self.detect(pcm[max(LID_SAMPLES, len(pcm)-4*SR):], pair)
            if tail != target or not .30 <= strength <= 1.:
                return None
        # Check all of a long reply, including the part beyond 14 seconds.
        for offset in range(LID_SAMPLES, len(pcm), LID_SAMPLES):
            if len(pcm) < LID_SAMPLES + int(1.5 * SR):
                break
            offset = min(offset, len(pcm) - LID_CONTEXT)
            for track in (peer, pcm):
                tail, strength = self.detect(track[offset:offset+LID_SAMPLES], pair)
                if tail and tail != target and strength >= .50:
                    return None
                if verify_tail and track is peer and (tail != target or strength < .70):
                    return None
        return peer, target, score

    def transcribe(self, audio, language=None, *, other_mic=None, voiced_seconds=0.):
        """Full-context beam pass on the final, possibly re-aligned mic interval."""
        with self.lock:
            self._last.empty = ("", None, 0.)
            self._last.other_mic = False
            self._last.suggestions = ()
            if self._closed or not len(audio):
                return self._empty("no_speech")
            pcm = _audio(audio)
            staff, client = self.dialog_languages or (None, None)
            if language and (language not in PACK or (client and language not in (staff, client))):
                return self._empty("pin")
            code, confidence = self.identify(pcm, (staff, client), voiced_seconds=voiced_seconds)
            weak_pair = (client and code and confidence < AUTO_MIN
                         and (confidence < .60 or len(pcm) >= LID_SAMPLES + LID_CONTEXT))
            suggest = not client and not code and self.suggestions()
            if (other_mic is not None and not language and staff and staff != client
                    and len(pcm) >= 1.5 * SR and confidence > 0. and (weak_pair or suggest)):
                try:
                    checked = self._check_other_mic(pcm, (staff, client), code, confidence, other_mic)
                except (RuntimeError, ValueError, IndexError, KeyError, TypeError):
                    # The optional second input can disappear during shutdown.
                    checked = None
                if checked:
                    pcm, code, confidence = checked
                    self._last.other_mic = True
            if not code:
                return self._empty("uncertain" if confidence else "no_speech")
            if not client and code == staff:
                return self._empty("staff_first", code, confidence)
            if language and language != code:
                return self._empty("mismatch", code, confidence)
            if client and confidence < PAIR_MIN:
                return self._empty("uncertain", code, confidence)
            model = self._model(code)
            with getattr(self, "_cpu_overlap", nullcontext)():
                text, token_score = model.recognize(pcm, DECODER.get(code, code), self.hints(code))
            text = text.strip()
            # An incorrect first choice would affect every turn until Stop.
            threshold = WORD_MIN if client else FIRST_WORD_MIN
            if not client and self._last.filtered_only:
                threshold = FILTERED_WORD_MIN
            if not client and getattr(self._last, "ranked_opening", False):
                threshold = max(threshold, .80)
            if not text or not threshold <= token_score <= 1.:
                return self._empty("weak_text", code, token_score)
            return text, code, confidence

class TinyPreview:
    """A single provisional reader. It cannot lock the language or publish to the UI."""

    def __init__(self, engine, key, pair):
        self.engine, self.key, self.pair = engine, key, pair
        self.future = self.stream = None
        self.code = None
        self.language_score = 0.
        self.side_window = self.change_at = self.probed_at = None
        self.cursor = self.checked = 0
        self.stamp = self.buf = None
        self.busy = False
        self.next_probe = 32 if pair[1] else 50   # 32 ms capture frames

    def close(self):
        if self.future is not None:
            self.future.cancel()
        self.stream = self.buf = self.future = self.stamp = None

    def matches(self, buf):
        if not self.checked:
            return True
        if self.buf is not buf or len(buf) < self.checked:
            return False
        if hasattr(buf, "stamp"):
            return self.stamp == buf.stamp(self.checked)
        return all(x is y for x, y in zip(self.stamp, buf))

    def _mark(self, buf, n):
        self.buf, self.checked = buf, n
        self.stamp = buf.stamp(n) if hasattr(buf, "stamp") else tuple(buf[:n])

    def tick(self, buf, window):
        """Poll once and submit only new samples. Never wait on the capture thread."""
        n = len(buf)
        if self.future is not None:
            if not self.future.done():
                return None
            setup = self.future.result()
            self.future = None
            if setup is None:
                self.next_probe = n + 24
                return None
            self.code, self.language_score, self.stream = setup
        if self.stream is None:
            if n >= self.next_probe and self.next_probe <= 220:
                self._mark(buf, n)
                self.future = self.engine.preview_setup(window(buf, 0, n), self.pair)
            return None
        result = self.stream.poll() if self.busy else None
        if result is not None:
            self.busy = False
        if not self.busy and n - self.cursor >= 6:
            if self.stream.submit(_audio(window(buf, self.cursor, n))):
                self._mark(buf, n)
                self.cursor, self.busy = n, True
        return result
