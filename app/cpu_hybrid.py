"""Ordinary ASR timing and processor budgets.

The stream observer is a suspended experiment for offline tests. Ordinary
conversations use the decoder's own timestamps and never start that worker.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from dataclasses import dataclass
import time

import numpy as np

from .asr_nemotron import capture_asr_tokens

# The general fact extractor covers formatted values and units. Also veto
# insertions of bare number words, which can otherwise turn a request into an
# order for a different quantity. This is a guard, never a transcription hint.
_COUNTS = {
    "en": ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
           "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy "
           "eighty ninety hundred thousand million billion dozen"),
    "ar": ("صفر واحد واحدة اثنان اثنين ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة عشرة عشرون ثلاثون أربعون "
           "خمسون ستون سبعون ثمانون تسعون مئة مائة ألف آلاف مليون"),
    "cs": ("nula jeden jedna dva tři čtyři pět šest sedm osm devět deset jedenáct dvanáct třináct "
           "čtrnáct patnáct šestnáct sedmnáct osmnáct devatenáct dvacet třicet čtyřicet padesát "
           "šedesát sedmdesát osmdesát devadesát sto tisíc milion"),
    "de": ("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn "
           "fünfzehn sechzehn siebzehn achtzehn neunzehn zwanzig dreißig vierzig fünfzig sechzig "
           "siebzig achtzig neunzig hundert tausend million"),
    "es": ("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
           "dieciséis diecisiete dieciocho diecinueve veinte treinta cuarenta cincuenta sesenta "
           "setenta ochenta noventa cien ciento mil millón millones"),
    "fr": ("zéro un une deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze "
           "quinze seize vingt trente quarante cinquante soixante cent mille million millions"),
    "hi": ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह "
           "उन्नीस बीस तीस चालीस पचास साठ सत्तर अस्सी नब्बे सौ हजार हज़ार लाख करोड़"),
    "it": ("zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici "
           "quattordici quindici sedici diciassette diciotto diciannove venti trenta quaranta "
           "cinquanta sessanta settanta ottanta novanta cento mille mila milione"),
    "ko": "영 일 이 삼 사 오 육 칠 팔 구 십 백 천 만 억 하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉 열 스물 서른 마흔 쉰 예순 일흔 여든 아흔",
    "nl": ("nul een één twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien "
           "vijftien zestien zeventien achttien negentien twintig dertig veertig vijftig zestig "
           "zeventig tachtig negentig honderd duizend miljoen"),
    "pl": ("zero jeden dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć jedenaście dwanaście "
           "trzynaście czternaście piętnaście szesnaście siedemnaście osiemnaście dziewiętnaście "
           "dwadzieścia trzydzieści czterdzieści pięćdziesiąt sześćdziesiąt siedemdziesiąt "
           "osiemdziesiąt dziewięćdziesiąt sto tysiąc milion"),
    "pt": ("zero um uma dois duas três quatro cinco seis sete oito nove dez onze doze treze catorze "
           "quatorze quinze dezesseis dezasseis dezessete dezassete dezoito dezenove dezanove vinte "
           "trinta quarenta cinquenta sessenta setenta oitenta noventa cem cento mil milhão milhões"),
    "tr": ("sıfır bir iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli altmış yetmiş "
           "seksen doksan yüz bin milyon milyar"),
    "vi": "không một hai ba bốn năm sáu bảy tám chín mười mươi trăm nghìn ngàn triệu tỷ",
}
# Digits and CJK numerals have a Unicode numeric value. Russian spelled
# amounts additionally go through the existing unit and scale parser.

def same_quantities(before, after, lang):
    """A gap is an insertion. Compare numbers only on this rare candidate path."""
    if sum(c.isnumeric() for c in after) != sum(c.isnumeric() for c in before):
        return False
    words = set(_COUNTS["en"].split())
    if lang == "ru":
        from .mt import MT
        words.update(MT._RU_UNIT_WORDS)
        words.update(MT._RU_SCALE)
    elif lang != "en":
        words.update(_COUNTS.get(lang, "").casefold().split())

    def numbers(text):
        return [w for w in text.casefold().split() if w in words]

    return numbers(before) == numbers(after)

def _processor_times():
    """GetSystemTimes includes idle in kernel ticks. No sampler thread or driver."""
    try:
        idle, kernel, user = c.c_uint64(), c.c_uint64(), c.c_uint64()
        if c.windll.kernel32.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
            return idle.value, kernel.value + user.value
    except (AttributeError, OSError, ValueError, c.ArgumentError):
        pass  # unknown host load still has the real decode and queue limits
    return None

def spoken_span(tap, lo, hi):
    """Outward-rounded word bounds from one approved read, in absolute blocks."""
    if not tap or len(tap) != 1 or not tap[0][0] or hi <= lo:
        return None
    onset = None
    edge = 0
    start = -1
    limit = (hi-lo) * 32
    for t in tap[0][0]:
        if not any(c.isalnum() for c in getattr(t, 'text', '') or ""):
            continue
        if not (getattr(t, 't0_ms', None) is not None and getattr(t, 't1_ms', None) is not None
                and 0 <= t.t0_ms < t.t1_ms <= limit+160
                and t.t0_ms >= start and t.t1_ms >= edge):
            return None
        if onset is None:
            onset = lo + int(t.t0_ms)//32
        start, edge = t.t0_ms, t.t1_ms
    if onset is not None:
        return onset, lo + (int(np.ceil(edge))+31)//32
    return None

def spoken_end(tap, lo, hi):
    """Only consider readings that leave at least 1.28 seconds unaccounted for."""
    span = spoken_span(tap, lo, hi)
    if span and (hi-span[1])*32 >= 1280:
        return span[1]
    return None

def calibrated_pause(ac, role, times, buf, start, edge, source):
    """Look for a quiet boundary when a read ends early in a two-sided conversation."""
    other = 'client' if role == 'staff' else 'staff'
    centers = ac._centers()
    if (source not in ("a", "b") or set(centers) != {role, other} or not start < edge < len(times)
            or len(times) != len(buf) or times[edge]-times[start] < 2.
            or times[-1]-times[edge] < 2.5):
        return None
    # Look only immediately after a timed word. Neither the duration of
    # the decoded text nor the relative gain of two USB devices is a cut.
    samples = buf[edge:edge+20]
    if len(samples) < 5:
        return None
    power = np.mean(np.stack(samples)**2, axis=1)
    floor = np.convolve(power, np.ones(3)/3, 'valid')
    k = int(np.argmin(floor))
    t = times[edge+k+1]
    a, b = max(times[start], t-2.4), min(times[-1], t+2.4)
    if not ac.sync_reliable(a, b):
        return None
    left = ac.comparable_levels(a, t-.21)
    right = ac.comparable_levels(t+.21, b)
    if not left or not right:
        return None
    old, new = centers[role], centers[other]
    before, after = left[0]-left[1], right[0]-right[1]
    delta = new-old
    changes = right[0]-left[0], right[1]-left[1]
    mic = int(source == "b")
    # The two calibrated positions must exchange sides. Global gain
    # adjustment or a lone dip on one input never establishes a handoff.
    if not (abs(delta) >= 2*ac.rel_db and (after-before)*delta > 0
            and abs(before-old) <= 2*ac.rel_db and abs(after-new) <= 2*ac.rel_db
            and min(abs(changes[0]),abs(changes[1])) >= ac.dir_db
            and changes[0]*changes[1] < 0 and abs(after-before) >= 3*ac.rel_db
            and 10*np.log10(floor[k]+1.e-12) <= min(left[mic], right[mic])-15.):
        return None
    return edge + max(0,k-2)  # keep a little pre-roll on the new side

class CpuPressure:
    """Keep an optional stream and an idle thread boost from competing with other work."""
    def __init__(self, logical=0, workers=0, *, counter=None, indices=()):
        self._counter = counter
        self._indices = tuple(str(i) for i in indices)
        self.last = self.at = None
        self.high = False
        self.logical, self.workers = logical, workers
        self.limit = self._candidate = self._quiet = 0
        self._own = 0.
        self._translated = False

    def _reserve(self, external):
        # Reserve only sustained load. Ignore a busy UI frame, avoid resizing
        # the native session on every sample, recover after three quiet ones.
        busy = int(external + .05) if external >= max(1.5, .14 * self.logical) else 0
        available = max(1, self.logical - busy)
        if available >= self.workers:
            self._candidate = 0
            self._quiet += 1
            if self._quiet >= 3:
                self.limit = 0
            return
        self._quiet = 0
        if self._candidate:
            target = max(self._candidate, available)
            if not self.limit or target < self.limit or target > self.limit + 1:
                self.limit = target
        self._candidate = available

    def _local_usage(self):
        if self._counter and self._indices:
            try:
                rows = self._counter.read()
                if rows and all(0 <= rows[0].get(i, -1) <= 100 for i in self._indices):
                    return sum(rows[0][i] for i in self._indices) * .01
            except (OSError, AttributeError, ValueError, TypeError, c.ArgumentError):
                self._counter = None
        return None

    def busy(self, now, *, translating=False):
        self._translated |= translating
        gap = now - self.at if self.at is not None else 0.
        if self.at is not None and 0. <= gap < .6:
            return self.high
        previous, own, skip = self.last, self._own, self._translated
        local = self._local_usage()
        self.at, self.last = now, _processor_times()
        self._own, self._translated = time.process_time(), translating
        if not previous or not self.last or not 0. < gap <= 2.:
            self.high = False
            self._candidate = self._quiet = 0
            if not self.last or gap < 0. or gap > 10.:
                self.limit = 0
            return False
        idle, total = self.last[0] - previous[0], self.last[1] - previous[1]
        if not 0 <= idle <= total or total <= 0:
            self.high = False
            self.limit = self._candidate = self._quiet = 0
            return False
        load = local / self.logical if local is not None and self.logical else 1. - idle / total
        self.high = load > (.75 if self.high else .85)
        if self.logical and self.workers and not skip:
            # FILETIME is in 100 ns units across all logical processors.
            # Subtract our own CPU time. The translator is a child process,
            # so never extrapolate its work into a smaller idle ASR budget.
            used = (total - idle) * 1e-7 / gap if local is None else local
            self._reserve(used - (self._own - own) / gap)
        return self.high

@dataclass(frozen=True)
class Evidence:
    text: str
    stable: str
    lang: str
    score: float
    tokens: tuple
    samples: int

class CpuStream:
    BLOCK = 512
    PACKET = 10                       # 320 ms of 16 kHz capture
    LIMIT = 110                       # third encoder update (3.52 s)
    CONTINUATION = 70                 # two updates after an ordinary chunk
    DEFERRED = 70                     # just two encoder updates after MT
    MAX_STEP = .63                    # native encoder updates are bursty
    MAX_RTF = .48

    def __init__(self, engine, key, lang, side, start, shown, *, deferred=False):
        self.engine, self.key = engine, key
        self.lang, self.side, self.shown = lang, side, shown
        self.start = self.cursor = start
        self.limit = self.DEFERRED if deferred else (self.CONTINUATION if start else self.LIMIT)
        self.stamp = self._peer_end = None
        self._blocks = ()
        self.observation = self.pending = self.pool = None
        self.spent = 0.
        self.slow = self.failed = self.warming = False
        self.pcm = np.empty(self.limit * self.BLOCK, dtype=np.float32)

    def _decode(self, part, first):
        t = time.monotonic()
        with capture_asr_tokens(True) as tokens:
            result = self.engine.preview(self, part, self.lang, start=first)
        return result, tokens, time.monotonic() - t

    def collect(self):
        """Poll, never wait for a speculative transcript."""
        future = self.pending
        if future is None or not future.done():
            return None
        self.pending = None
        result, tokens, cost = future.result()
        samples = (self.cursor - self.start) * self.BLOCK
        self.spent += cost
        if result is None:
            self.failed = True
            return None
        if cost > self.MAX_STEP or (samples >= 20480 and self.spent > samples / 16000 * self.MAX_RTF):
            self.slow = True
            return None
        text, score, stable = result
        if not text or not stable or not text.startswith(stable):
            self.observation = None
            return None
        if (not tokens and self.observation and self.observation.text == text
                and self.observation.stable == stable):
            return None  # unchanged cached revision
        self.observation = Evidence(text, stable, self.lang, score, tuple(tokens), samples)
        return self.observation

    def _peer_packet(self, buf, read, select, end):
        """Only extend a peer recording if alignment to every previous sample holds."""
        if end <= self._peer_end:
            return True
        hi = min(len(buf), self.start + self.limit)
        raw = read(buf, self.start, hi)
        peer = select(raw, hi)
        sent = (self.cursor - self.start) * self.BLOCK
        if (peer is raw or peer.size != (hi-self.start)*self.BLOCK
                or not np.array_equal(peer[:sent], self.pcm[:sent])):
            return False
        self.pcm[sent:peer.size] = peer[sent:]
        self._peer_end = hi
        return True

    def submit(self, buf, read, select=None, *, peer=None):
        """Copy one packet from the capture buffer on the owning thread."""
        size = self.cursor - self.start
        # The first encoder update needs 1.28 s. If those samples are
        # already present, avoid three empty snapshots and channel ticks.
        warmup = (not size and not self.shown and getattr(self.engine, "threads", 0) >= 5
                  and len(buf) >= self.cursor + 4 * self.PACKET)
        count = self.PACKET * (4 if warmup else 1)
        end = self.cursor + count
        if (self.pending is not None or self.failed or self.slow
                or size + count > self.limit or end > len(buf)):
            return
        # Even unchanged native revisions advance the cursor. Verify the
        # previous capture before replacing its stamp with a later one.
        if size and not self.continuous(buf, read):
            return False
        part = self.pcm[size * self.BLOCK:(size + count) * self.BLOCK]
        if peer is not None and size == 0:
            length = min(peer.size, self.pcm.size)
            self.pcm[:length] = peer[:length]
            self._peer_end = self.start + length // self.BLOCK
        if self._peer_end is None:
            part[:] = read(buf, self.cursor, end)
        elif not self._peer_packet(buf, read, select, end):
            return False
        if hasattr(buf, "stamp"):
            self.stamp = (buf, buf.stamp(end))
        elif self._peer_end is not None:
            self._blocks = tuple(buf)[:end]
        if self.pool is None:
            self.pool = ThreadPoolExecutor(1, thread_name_prefix="cpu-asr-preview")
        self.pending = self.pool.submit(self._decode, part, size == 0)
        self.cursor = end
        return True

    def continuous(self, buf, read):
        if self.cursor > len(buf):
            return False
        if self.stamp is not None:
            source, mark = self.stamp
            return buf is source and buf.stamp(self.cursor) == mark
        if self._blocks:
            return all(old is cur for old, cur in zip(self._blocks, buf))
        n = (self.cursor - self.start) * self.BLOCK
        return not n or np.array_equal(self.pcm[:n], read(buf, self.start, self.cursor))

    def matching(self, pcm, start):
        """No crossing a cut, a microphone substitution or a trimmed prefix."""
        obs = self.observation
        if (obs and not self.slow and not self.failed and start == self.start
                and obs.samples <= pcm.size
                and np.array_equal(pcm[:obs.samples], self.pcm[:obs.samples])):
            return obs
        return None

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = self.pending = None
            self.engine.cancel_preview(self)
