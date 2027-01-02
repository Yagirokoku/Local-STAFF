"""Opt-in English spellings. Only operator input is stored, never recognition results."""
import json
import os
import re
import tempfile
from pathlib import Path

from .domainvocab import MAX_CHARS, MAX_TERMS

MAX_BYTES = 4096
# Keep these inactive unless the operator added the corresponding English name.
# A component such as Air or Pro on its own must never rewrite ordinary speech.
_MODIFIERS = {"air", "pro", "max", "plus"}
_READINGS = {
    "macbook": ("макбук|мак бук|мэкбук", "マックブック"),
    "air": ("эйр|эир|эйер", "エアー|エア"),
    "pro": ("про", "プロ"),
    "max": ("макс", "マックス"),
    "plus": ("плюс", "プラス"),
    "iphone": ("айфон", "アイフォン|アイフォーン"),
    "ipad": ("айпад|айпэд", "アイパッド"),
    "airpods": ("эйрподс|эйр подс|эйрподз", "エアポッズ"),
    "android": ("андроид", "アンドロイド"),
    "bluetooth": ("блютуз|блютус", "ブルートゥース"),
    "wifi": ("вайфай|вай фай|вай-фай", "ワイファイ"),
    "google": ("гугл", "グーグル"),
    "microsoft": ("майкрософт", "マイクロソフト"),
    "windows": ("виндовс|виндоус", "ウィンドウズ"),
    "check-in": ("чекин|чек-ин|чек ин", "チェックイン"),
    "check-out": ("чекаут|чек-аут|чек аут", "チェックアウト"),
    "cashback": ("кешбэк|кэшбэк", "キャッシュバック"),
    "online": ("онлайн", "オンライン"),
    "delivery": ("деливери", "デリバリー"),
    "premium": ("премиум", "プレミアム"),
}
_LETTERS = {
    "ru": "эй би си ди и эф джи эйч ай джей кей эл эм эн оу пи кью ар эс ти ю ви дабл-ю икс уай зед".split(),
    "ja": "エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット".split(),
}
_HYPHEN = r"[-‐‑–]"
_SEP = r"[ \t‐‑–-]?"
# The scripts abutting a name in Japanese are often kanji or hiragana particles.
_WORD = r"0-9A-Za-zÀ-ɏ\u0300-\u036f\u0400-\u052f_"
_KANA = r"ァ-ヺー"
_ENGLISH = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9.+#&/' -]*[a-zA-Z0-9+#]")

class InvalidTerm(ValueError):
    def __init__(self, line=0):
        self.line = line
        super().__init__("Invalid English dictionary")

def _reading_key(token):
    key = token.lower()
    return "wifi" if key == "wi-fi" else key

def _piece(token, code, compound):
    """Return an exact-match pattern and a preferred acoustic hint."""
    key = _reading_key(token)
    latin = re.escape(token).replace(r"\-", _HYPHEN)
    if key == "wifi":
        latin = "wi" + _SEP + "fi"
    acronym = re.fullmatch(r"[A-Z]{2,5}(?:-[A-Z])?", token)
    # Ordinary "it", "us" or "ai" in Latin-script speech are not evidence of initials.
    if acronym and len(token) == 2 and code == "en":
        latin = "(?-i:" + latin + ")"
    if acronym and "-" in token:
        latin = token[:-2] + _SEP + token[-1]
    if code not in _LETTERS:
        return latin, token
    if key in _READINGS and (compound or key not in _MODIFIERS):
        readings = _READINGS[key][code == "ja"].split("|")
        # Preserve proper-name capitalization in decoder hints. Matching is case-insensitive.
        hint = readings[0].capitalize() if code == "ru" and token[0].isupper() else readings[0]
        return "(?:" + "|".join([latin, *map(re.escape, readings)]) + ")", hint
    if acronym:
        letters = [_LETTERS[code][ord(c) - 65] for c in token if c != "-"]
        spoken = _SEP.join(map(re.escape, letters))
        if "-" in token:
            spoken += "|" + token[:-2] + _SEP + re.escape(letters[-1])
        # Only restore spelled letters already present in the ASR output.
        # Boosting their phonetic sequence created a false USB-C on unrelated speech.
        return "(?:" + latin + "|" + spoken + ")", token
    return latin, token

def same_reading(token, spoken, lang):
    """Check an identifier already present in one read. Never generate a new name."""
    if lang not in _LETTERS or not token.isascii() or not spoken:
        return False
    key = _reading_key(token)
    if key in _READINGS and key not in _MODIFIERS:
        return spoken.casefold() in _READINGS[key][lang == "ja"].split("|")
    if re.fullmatch(r"[A-Z]{2,5}(?:-[A-Z])?", token):
        return re.sub(_SEP, "", spoken.casefold()) == "".join(
            _LETTERS[lang][ord(c)-65] for c in token if c != "-")
    return False

class Dictionary:
    def __init__(self, words):
        if not isinstance(words, list) or len(words) > MAX_TERMS:
            raise InvalidTerm(MAX_TERMS + 1)
        seen, names = set(), []
        for line, item in enumerate(words, 1):
            if not isinstance(item, str) or not item.isascii() or not item.isprintable():
                raise InvalidTerm(line)
            word = " ".join(item.split())
            if (len(word) > MAX_CHARS or not _ENGLISH.fullmatch(word)
                    or not re.search("[A-Za-z]", word) or len(word.split()) > 4):
                raise InvalidTerm(line)
            key = word.lower().replace("-", "").replace(" ", "")
            if key in seen:
                raise InvalidTerm(line)
            seen.add(key)
            names.append(word)
        self.words = tuple(names)
        self.patterns = {}
        self.hints = {}
        if not names:
            return
        for code in ("en", "ja", "ru"):
            forms, primary, extra = {}, [], []
            for name in names:
                parts = name.split()
                patterns, readings = zip(*(_piece(p, code, len(parts) > 1) for p in parts))
                # Kana often runs together. Allow a joined model suffix, but do
                # not turn arbitrary neighbouring words into a compound name.
                joined = len(parts) == 2 and parts[-1].lower() in _MODIFIERS
                sep = _SEP if code == "ja" or joined else r"[ \t]"
                forms[name] = sep.join(patterns)
                primary.append(("" if code == "ja" and all(not r.isascii() for r in readings)
                                else " ").join(readings))
                # Never boost an isolated model suffix (Air/Pro/etc).
                if len(parts) > 1 and not readings[0].isascii() and parts[0].lower() not in _MODIFIERS:
                    extra.append(readings[0])
            self.hints[code] = tuple(dict.fromkeys(
                h for h in [*primary, *extra, *names] if len(h) <= MAX_CHARS))[:MAX_TERMS]
            # A single left-to-right substitution. Longer registered names win,
            # and a replacement can never become input to another replacement.
            order = sorted(names, key=len, reverse=True)
            body = "|".join("(" + forms[name] + ")" for name in order)
            chars = _WORD + (_KANA if code == "ja" else "")
            self.patterns[code] = (re.compile(
                rf"(?<![{chars}])(?:{body})(?![{chars}])", re.I), order)

    def apply(self, text, lang):
        if not self.words or not text:
            return text
        pattern, names = self.patterns.get(lang, self.patterns["en"])
        return pattern.sub(lambda m: names[m.lastindex - 1], text)

    def kept(self, original, back, lang):
        """A round trip cannot silently drop, add or swap registered names."""
        if not self.words:
            return True
        pattern, _ = self.patterns.get(lang, self.patterns["en"])
        return (sorted(m.lastindex for m in pattern.finditer(original))
                == sorted(m.lastindex for m in pattern.finditer(back)))

    @classmethod
    def read(cls, path: Path):
        try:
            with path.open("rb") as source:
                data = source.read(MAX_BYTES + 1)
        except FileNotFoundError:
            return cls([])
        if len(data) > MAX_BYTES:
            raise InvalidTerm()
        return cls(json.loads(data.decode("utf-8-sig")))

    def save(self, path: Path):
        if not self.words:
            path.unlink(missing_ok=True)
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_text(json.dumps(self.words, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
