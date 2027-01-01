# -*- coding: utf-8 -*-
""

TERMS: dict[str, list[str]] = {}

MAX_TERMS = 16
MAX_CHARS = 32

def configured_terms(mapping, languages):
    """Validate once at load. A scalar must never be split into letters."""
    out = {}
    if not isinstance(mapping, dict):
        return out
    for lang, items in mapping.items():
        if not isinstance(lang, str) or not isinstance(items, list):
            continue
        code = lang.strip().lower()
        if code not in languages:
            continue
        words = []
        for item in items:
            if not isinstance(item, str) or not item.isprintable():
                continue
            word = item.strip()
            if (0 < len(word) <= MAX_CHARS and any(c.isalpha() for c in word)
                    and word not in words):
                words.append(word)
                if len(words) == MAX_TERMS:
                    break
        if words:
            out[code] = tuple(words)
    return out

def terms(code: str, extra=None):
    ""
    lst = TERMS.get(str(code or "").strip().lower()) or []
    ex = [str(w).strip() for w in (extra or [])
        if 0 < len(str(w).strip()) <= MAX_CHARS]
    out: list[str] = []
    for w in ex + lst:
        if w and w not in out:
            out.append(w)
    return (out[:MAX_TERMS] or None)
