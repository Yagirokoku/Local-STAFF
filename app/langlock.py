# -*- coding: utf-8 -*-
""
from __future__ import annotations

import re

#

LOCALE = {"en": "en-US", "zh": "zh-CN", "ko": "ko-KR", "vi": "vi-VN", "hi": "hi-IN",
          "ar": "ar-AR", "ru": "ru-RU", "pl": "pl-PL", "nl": "nl-NL",
          "cs": "cs-CZ", "pt": "pt-PT",
          "es": "es-ES", "fr": "fr-FR", "it": "it-IT", "de": "de-DE", "tr": "tr-TR",
          "ja": "ja-JP"}

SUPPORTED = tuple(LOCALE)

def retired_language(code) -> bool:
    ""
    return isinstance(code, str) and code.strip().lower().replace("_", "-").split("-")[0] in ("uk", "ukr")

SCRIPT = {"ru": ("cyr",), "ja": ("ja", "han"), "ko": ("ko",),
          "zh": ("han",), "th": ("th",), "ar": ("ar",), "hi": ("deva",)}

DIACRITICS = {"pl": "ąćęłńśźż", "cs": "ěščřůáí", "sk": "ěščžťĺ", "hu": "áéíóöüű",
              "pt": "ãõçáéíóú", "es": "ñáéíóú", "fr": "àâçéèêîôûù", "it": "àèéìòù",
              "ro": "ăâîșț", "de": "äöüß", "sv": "äöå", "tr": "ığşçöü",
              "vi": "àáảãạèéẻẽẹềỉộôơơ"}

RANGES = {"cyr": [(0x0400, 0x04FF)], "ja": [(0x3040, 0x30FF)],
          "ko": [(0x1100, 0x11FF), (0xAC00, 0xD7AF)], "han": [(0x4E00, 0x9FFF)],
          "th": [(0x0E00, 0x0E7F)], "ar": [(0x0600, 0x06FF)],
          "deva": [(0x0900, 0x097F)], "lat": [(0x0061, 0x007A)]}

MIN_P_CONFIRM = 0.60
MIN_PAIR_P = 0.80
MIN_TURN_S = 2.5
MIN_TEXT = 6

def script_of(code: str) -> tuple:
    ""
    return SCRIPT.get(code, ("lat",))

def count_kind(t: str, kind: str) -> int:
    ""
    rng = RANGES[kind]
    return sum(1 for c in t.lower() if any(lo <= ord(c) <= hi for lo, hi in rng))

def alien_letters(t: str, code: str) -> int:
    ""
    exp = script_of(code)
    return sum(count_kind(t, k) for k in RANGES if k not in exp)

def script_ok(t: str, code: str) -> bool:
    ""
    exp = script_of(code)
    mine = sum(count_kind(t, k) for k in exp)
    return mine >= 3 and mine >= alien_letters(t, code)

# One structured Latin identifier in otherwise local speech. This is never
# proof of a language, a person, or a license to rewrite the transcript.
_INLINE_ID = re.compile(
    r"(?<![A-Za-z])(?:[A-Z]{2,5}(?:[-‑‐][A-Z0-9]{1,4})?"
    r"|[A-Z][a-z]{1,3}[-‑‐][A-Z][a-z]{1,3}"
    r"|[A-Z]?[a-z]{1,10}(?:[A-Z][a-z]{0,9}){1,3}(?: [A-Z][a-z]{1,3})?)(?![A-Za-z])")

_NAME_FRAGMENT = re.compile(r"[A-Z][A-Za-z0-9]+(?:[-‑' ][A-Z][A-Za-z0-9]+){0,3}")

def inline_identifier(text: str, code: str, *, partial=False) -> bool:
    """A title-cased name may justify waiting, never accepting a transcript."""
    if code not in LOCALE or "lat" in script_of(code) or len(text) > 100:
        return False
    match = _NAME_FRAGMENT.search(text) if partial else _INLINE_ID.search(text)
    if match is None:
        return False
    rest = text[:match.start()] + text[match.end():]
    return (not alien_letters(rest, code)
            and sum(count_kind(rest, k) for k in script_of(code)) >= 3)

def plausible(t: str, code: str) -> bool:
    ""
    sig = DIACRITICS.get(code)
    if not sig:
        return True
    letters = count_kind(t, "lat")
    if letters < 15:
        return True
    return any(c in sig for c in t.lower())

def norm(t: str) -> str:
    ""
    return "".join(c for c in t.lower() if c.isalnum())

class LangLock:
    ""

    def __init__(self, staff: str = "ja", client: str | None = None):
        self.staff = staff if staff in LOCALE else "ja"
        self.client = client if client in LOCALE else None
        self.manual = self.client is not None
        self.confirmed = self.client is not None
        self.role = "client"

    def set_staff(self, code: str) -> None:
        ""
        if code and code in LOCALE:
            self.staff = code

    def set_client(self, code: str | None) -> None:
        ""
        if code is None:
            self.clear_client()
            return
        if code in LOCALE:
            self.client = code
            self.manual = True
            self.confirmed = True
            self.role = "client"

    def clear_client(self) -> None:
        ""
        self.client = None
        self.manual = False
        self.confirmed = False
        self.role = "client"

    def pair(self) -> list[str]:
        ""
        return [self.staff] if not self.client else [self.staff, self.client]

    def plan(self, pin_role: str | None = None, pair_guess: str | None = None) -> str:
        ""
        role = pin_role or self.role
        if role == "client" and self.client:
            return self.client
        return self.staff

    def confirm_candidate(self, wide_code: str, wide_p: float, pair_code: str,
                          pair_p: float, text: str, code: str,
                          duration_s: float) -> bool:
        ""
        if self.manual:
            return False
        if not code or code not in LOCALE or code == self.staff:
            return False
        if wide_code != code or wide_p < MIN_P_CONFIRM:
            return False
        if pair_code != code or pair_p < MIN_PAIR_P:
            return False
        if duration_s < MIN_TURN_S:
            return False
        if not script_ok(text, code) or not plausible(text, code):
            return False
        if len(norm(text)) < MIN_TEXT:
            return False
        self.client = code
        self.confirmed = True
        self.manual = False
        self.role = "client"
        return True

    def note_role(self, code: str | None) -> None:
        ""
        self.role = "staff" if code == self.staff else "client"
