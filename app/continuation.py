"""Conservative text boundaries for a short, interrupted utterance."""
import re
import unicodedata

# Text only. Speaker, device, timing and session checks are in server.py.
_END = re.compile(r"[!?！？؟।。．.؛;；]['\"”’»」』）)]*$")
_LINK = re.compile(r"[,，、:：…—–-]$|\.{2,}$")
_START = re.compile(r"^(?:[a-zа-яёà-öø-ÿ]+\s+)?(?:[¿¡]|https?://)", re.I)
# Standalone acknowledgements and discourse turns are common false positives.
_ACK = frozenset("""
да нет хорошо понятно понял поняла спасибо ладно здравствуйте привет пока конечно
ok okay yes no yeah sure thanks hello right fine sorry hi bye
はい いいえ ありがとう ありがとうございます わかりました 了解 そうです
是 好的 不 谢谢 你好 네 아니요 감사합니다
oui non merci bonjour ja nein danke hallo sí gracias vale hola sim obrigado grazie
""".split())
_OPEN = re.compile(
    r"(?:^|\s)(?:хотел(?:а|и)? бы|(?:мне|нам) (?:бы|надо|нужен|нужн[аоы])|"
    r"хочу|хотим|можно ли|у меня|у нас|мне нужно будет|не могли бы вы|"
    r"могу ли я|можете ли вы|я бы|дело в том что|скажите пожалуйста|"
    r"(?:i|we) (?:need|want|would like)(?: to)?|i['’]d like(?: to)?|could you|can i|"
    r"je voudrais|ich möchte|quisiera|necesito|eu gostaria de|vorrei)$")
_EAST_OPEN = re.compile(r"(?:を|ので|けれども?|ですが|と思って|ござい|したいのは|"
                        r"我想|我需要|请问|因为|如果|하고 싶은데|하려고)$")
_DEPENDENT = re.compile(r"^(?:котор(?:ый|ая|ое|ые|ую)|потому что|чтобы|"
                        r"because|which|that means|parce que|weil|porque)\b", re.I)
_PURPOSE = re.compile(r"(?:^|\s)(?:приш[её]л|пришла|пришли|приехал[аи]?|заш[её]л|"
                      r"зашла|зашли|звоню|решил[аи]?|планирую|пытал(?:ся|ась))$")
_INFINITIVE = re.compile(r"^(?:(?:не|просто|сначала|сегодня|завтра)\s+)?"
                         r"[а-яё]+(?:ть|ти|чь)(?:ся)?\b", re.I)
_NEW_TURN = re.compile(r"^(?:спасибо|до свидания|здравствуйте|извините|хорошо я понял[а]?|"
                       r"да я понял[а]?|нет спасибо|thank you|thanks|goodbye|"
                       r"no thanks|merci beaucoup|vielen dank)\b")

def _flat(text):
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.casefold()).split())

def combine(left, right, dangling, *, close_voice=False):
    """Return the original words with a single repaired boundary, or None."""
    a, b = left.strip(), right.strip()
    a = re.sub(r"(?:\.\s*){2,}$", "…", a)
    if not a or not b or len(a) + len(b) > 156 or min(len(a), len(b)) > 58:
        return None
    x, y = _flat(a), _flat(b)
    if (not x or not y or x == y or x in _ACK or y in _ACK
            or _NEW_TURN.match(y) or x in ("спасибо я понял", "да хорошо", "я понял", "я поняла")):
        return None
    if re.search(r"[!?！？؟।][\s\"”’»」』）)]*$", a) or _START.match(b):
        return None
    if re.search(r"[.。!?！？]\s*\S", a) or re.search(r"[!?！？]\s*\S", b):
        return None
    if re.search(r"\b(?:для|без|после|до|из|к|у|про|от|при)$", x) and re.match(
            r"^(?:мы|вы|я|они|он|она|ты)\b", y):
        return None
    # Do not silently create a new price, date, decimal, range or part number.
    if a.rstrip(".,，。:…–—- ")[-1:].isdigit() and b[0].isdigit():
        return None
    link = bool(_LINK.search(a))
    purpose = (_PURPOSE.search(x) and _INFINITIVE.match(y)) or (
        re.search(r"(?:^|\s)(?:i came|we came|i am here|i m here|we re here)$", x)
        and y.startswith("to "))
    # Automatic punctuation can close a sentence before a causal clause.
    # Only a clear dependent clause can repair a period, never a question.
    dependent = bool(_DEPENDENT.match(b))
    causal = (close_voice and dependent and a.endswith(".")
              and not re.search(r"[!?！？؟]", b)
              and y.startswith(("потому что ", "чтобы ", "because ", "parce que ", "porque ", "weil ")))
    explicit = bool(_OPEN.search(x) or _EAST_OPEN.search(x) or purpose or causal)
    if _END.search(a) and not link and not explicit:
        return None
    if not (explicit or link or dangling(a) or dependent):
        # ASR often omits punctuation in both fragments. A strong *independent*
        # voice match can support an open boundary, never override a full stop,
        # an acknowledgement, an apparent restart or repeated recognition.
        if (not close_voice or not a[-1].isalnum() or not b[0].isalnum()
                or x in y or y in x or len(x) < 3 or len(y) < 3
                or re.match(r"^(?:да|нет|хорошо|ладно|привет|пока|у меня|я|мы|это|"
                            r"yes|no|ok|okay|hello|i|we|sorry|hi|bye|はい|いいえ)\b", y)):
            return None
    if explicit or link:
        a = a.rstrip(".。．… ")
    if not a:
        return None
    if (causal or re.match(r"^(?:Мне|Мы|Нам|Вы|Я|Она|Он|Они|Это|Чтобы|Потому|Если|The|My|Our|To|A|An|We|You)\b", b)
            or (explicit and re.match(r"^[А-ЯЁ][а-яё]", b) and (
                _INFINITIVE.match(b) or re.match(r"^(?:Сломал[аио]?с[ья]|Не|Есть|Возникла|Пропал[аои]?)\b", b)))):
        b = b[0].lower() + b[1:]
    # No deduplication, translation or case folding of actual spoken tokens.
    compact = any(unicodedata.name(ch, "").startswith(("CJK", "KATAKANA", "HIRAGANA"))
                  for ch in (a[-1], b[0]))
    return a + ("" if compact or a.endswith("、") else " ") + b
