"""An unread opening and an equivalent spoken/digit ending in the same turn."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import server as s


def recover(tail, full, *, confidence=.945, code=None, rescue=True, previous=.9585,
            split=None, **attrs):
    client = s.sess.cust_lang
    audio = np.zeros(126*512, dtype="f")
    flags = bytearray(126)
    flags[14:108] = [1]*94
    calls = []
    def decode(x, lang):
        assert x is audio and lang == client
        calls.append(len(x))
        return full, code or client, confidence
    state = dict(shared=True, aux=object(), utt_id="test", _asr_pin=decode,
                 _skip_spans=[(0, 69)], _own=True, _buf_v=flags, buf_pre=14,
                 _turn_gen=2, _src_gen=2, rec_blocks=115, rec_lang=client, rec_text=tail,
                 _sp_snap=dict(nb=126, spans=[dict(b0=14, b1=108, attr="self")],
                               pending_cut=None), resolved="client")
    if not rescue:
        state.update(_skip_spans=[], rec_blocks=65, _sp_snap=dict(
            nb=126, pending_cut=86, spans=[dict(b0=14, b1=72, attr="self"),
                                          dict(b0=86, b1=108, attr="pend")]))
    state.update(attrs)
    ch = SimpleNamespace(**state)
    if split is None:
        split = 0 if rescue else tail.find(". ")+1
    def read():
        return s.Channel._context_end(ch, audio, tail, client, previous, whole=True,
                                      rescue=rescue, split_at=split)
    result = read()
    assert read() is None and len(calls) <= 1
    return result[0] if result else None


def evidence(prefix, length, parts, extra=0, trust=.96):
    def packet(rows):
        return [([SimpleNamespace(text=t, t0_ms=start, t1_ms=start+80, p=p)
                  for t, start, p in rows], "")]
    short = packet([(t, i, trust) for t, i in parts])
    whole = packet([(prefix, 200, .98)] + [(t, 2016+i+extra, .98) for t, i in parts])
    return s._HybridOverlap(prefix, length, 288, short, whole)


def check_opening():
    prefix = "My booking is for."
    joined = "My booking is for Green Valley."
    proof = evidence(prefix, 1824, [(" Green", 640), (" Valley", 1440)])
    flags = bytearray(120)
    flags[14:98] = [1]*84
    audio = np.zeros(120*512, dtype="f")

    def test(ending=joined, overlap=proof, p=.962, **attrs):
        state = dict(shared=True, aux=object(), utt_id="first", resolved=None, rec_blocks=72,
                     rec_lang="en", rec_text=prefix, _own=True, _buf_v=flags,
                     _src_gen=0, _turn_gen=0, _asr_pin=lambda a, l: (ending, "en", p),
                     _sp_snap=dict(nb=120, spans=[dict(b0=14, b1=98, attr="self")]))
        state.update(attrs)
        ch = SimpleNamespace(**state)
        answer = s.Channel._context_end(ch, audio, prefix, "en", 0., whole=True,
                                        rescue=False, overlap=overlap)
        assert ch.resolved == state["resolved"] and s.sess.cust_lang is None
        return answer[0] if answer else None

    with (patch.object(s, "dlg_log"), patch.object(s, "overloaded", return_value=False),
          patch.object(s, "asr_on_card", return_value=True),
          patch.object(s, "asr", SimpleNamespace(hybrid_enabled=True)),
          patch.object(s, "sess", SimpleNamespace(staff_lang="ja", cust_lang=None,
                                             mic_profile="dual_omni", lang_mode="auto"))):
        assert test() == joined
        assert test(overlap=None) is None
        assert test(ending="My booking is for Green Village.") is None
        assert test(ending="My booking is not for Green Valley.") is None
        assert test(p=.925) is None
        assert test(resolved="staff") is None
        assert test(_lang_hyp=True) is None
        assert test(_turn_gen=1) is None
        assert test(_skip_spans=[(0, 30)]) is None
        assert test(_diar_gap=True) is None
        assert test(_buf_v=bytearray(120)) is None
        assert test(_aux_owned=True) is None
        assert test(overlap=proof._replace(whole=[])) is None
        for params in (dict(extra=-400), dict(trust=.6), dict(trust=float("nan"))):
            bad = evidence(prefix, 1824, [(" Green", 640), (" Valley", 1440)], **params)
            assert test(overlap=bad) is None
        with patch.object(s.sess, "lang_mode", "manual"):
            assert test() is None
        with patch.object(s, "overloaded", return_value=True):
            assert test() is None
        with patch.object(s.asr, "hybrid_enabled", False):
            assert test() is None


def check_repeated_join():
    prefix = "You can pay when you pick it."
    repeated = prefix + " When you pick it up."
    full = "You can pay when you pick it up."
    audio = np.zeros(85*512, dtype="f")
    flags = bytearray([1]*64+[0]*21)

    def test(shift=0, shared=800, source=repeated, result=full, **attrs):
        tokens = [SimpleNamespace(text=t, t0_ms=p+shift, t1_ms=p+shift+80, p=.98)
                  for t, p in (("You can pay", 480), (" when", 1200), (" you", 1440),
                               (" pick", 1600), (" it", 1760), (" up.", 2000))]
        proof = s._HybridOverlap(prefix, 1696, shared, None, [(tokens, "")])
        state = dict(shared=True, aux=object(), utt_id="bill", _own=True, _buf_v=flags,
                     _src_gen=2, _turn_gen=2, rec_text=source, rec_lang="en", rec_blocks=74,
                     resolved="client", _asr_pin=lambda a, l: (result, "en", .99),
                     _sp_snap=dict(nb=85, spans=[dict(b0=14, b1=64, attr="self")]))
        state.update(attrs)
        return s.Channel._context_end(SimpleNamespace(**state), audio, source, "en", .98,
                                      whole=True, rescue=False, overlap=proof)
    with (patch.object(s, "dlg_log"), patch.object(s, "overloaded", return_value=False),
          patch.object(s, "asr_on_card", return_value=True),
          patch.object(s, "asr", SimpleNamespace(hybrid_enabled=True)),
          patch.object(s, "sess", SimpleNamespace(staff_lang="ja", cust_lang="en",
                                                 mic_profile="dual_omni", lang_mode="auto"))):
        assert test()[0] == full
        assert test(shift=450) is None and test(shift=-450) is None
        assert test(shared=192) is None
        assert test(_diar_gap=True) is None
        assert test(_skip_spans=[(0,20)]) is None
        assert test(_turn_gen=1) is None
        assert test(result=repeated)[0] == repeated
        assert test(result=full.replace("pay", "pay now")) is None
        # A one-word join already aligns through the original two anchors.
        prefix = "It's just a regular thirteen."
        assert test(source=prefix + " Thirteen inch screen.",
                    result="It's just a regular thirteen inch screen.")[0].endswith("inch screen.")
        assert not s._hybrid_duplicate_at(prefix + " Thirteen inch screen.", len(prefix))


def check():
    tail = "На тринадцать дюймов."
    full = "Нужен чехол на 13 дюймов."
    with (patch.object(s, "dlg_log"), patch.object(s, "overloaded", return_value=False),
          patch.object(s, "asr_on_card", return_value=True),
          patch.object(s, "asr", SimpleNamespace(hybrid_enabled=True)),
          patch.object(s, "sess", SimpleNamespace(staff_lang="ja", cust_lang="ru",
                                                  mic_profile="dual_omni"))):
        assert recover(tail, full) == full
        assert recover("На 13 дюймов.", full.replace("13", "тринадцать")) == full.replace("13", "тринадцать")
        assert recover(tail, full, _skip_spans=[]) is None
        assert recover(tail, full, _skip_spans=[(20, 85)]) is None
        assert recover(tail, full, confidence=.80) is None
        assert recover(tail, full, code="ja") is None
        assert recover(tail, full, _own=False) is None
        assert recover(tail, full, _turn_gen=1) is None
        assert recover(tail, full, _diar_gap=True) is None
        assert recover(tail, full, diar_ov=.9) is None
        assert recover(tail, full, _diar_ambiguous_at=60) is None
        assert recover(tail, full, _aux_owned=True) is None
        assert recover(tail, full, _buf_v=bytearray(126)) is None
        assert recover(tail, full, _buf_v=bytearray([1]*92)) is None
        assert recover(tail, full, resolved="staff") is None
        assert recover(tail, full, _skip_spans=[(0, 20), (40, 85)]) is None
        assert recover(tail, full, _sp_snap=dict(nb=126, spans=[], pending_cut=40)) is None
        for change in ("14 дюймов", "13 дронов", "13 часов", "13 долларов", "13 или 14 дюймов"):
            assert recover(tail, "Нужен чехол на " + change + ".") is None, change
        assert recover(tail, "Нужен чехол не на 13 дюймов.") is None
        assert recover(tail, "Нужен чехол на 13 дюймов завтра.") is None
        assert recover(tail, "Цена 13 дюймов.") is None
        assert recover("На тринадцать часов.", "Забронируйте на 13 часов.") is None
        assert recover("За двести долларов.", "Куплю билеты за 200 долларов.") is None
        assert recover("На двадцать дней.", "Оформите страховку на 20 дней.") is None
        for lang, part, sentence in (
            ("ru", "На двенадцать билетов.", "Мне нужен счёт на 12 билетов."),
            ("ru", "Для двадцати пяти гостей.", "Подготовьте номера для 25 гостей."),
            ("ru", "На 15 человек.", "У нас бронь на пятнадцать человек."),
            ("ru", "Для тридцати посетителей.", "Нужны аудиогиды для 30 посетителей."),
            ("ru", "На тринадцать дронов.", "Сделайте заказ на 13 дронов."),
            ("ja", "全部で十二名です。", "会議の参加者は全部で12名です。"),
            ("zh", "共有十二张票。", "我们一行共有12张票。"),
        ):
            with patch.multiple(s.sess, staff_lang="en", cust_lang=lang):
                assert recover(part, sentence) == sentence, lang
        for sentence in ("Нужна бронь на 12 дней.", "Выдайте на 12 мест.",
                         "Возврат на 10 билетов.", "Верните за 12 билетов.",
                         "Нужен счёт на 12 билетов и 2 чемодана.",
                         "Нужен счёт на 12 билетов завтра."):
            assert recover("На двенадцать билетов.", sentence) is None
        # A coincidental match at both ends must not bypass the quantity check.
        guests = "На семнадцать гостей."
        booking = "У нас бронь на 17 гостей."
        assert recover(guests, booking) == booking
        assert recover(guests, booking, _turn_gen=1) is None
        assert recover(guests, "У нас бронь на 18 гостей.") is None
        assert recover(guests, "У нас бронь не на 17 гостей.") is None
        assert recover("На сорок пять гостей.", "У нас бронь на 45 гостей в среду.") is None
        assert recover("На восемнадцать мест.", "Нужен автобус на 19 мест.") is None
        ordered = "Я хочу заказать стол. На семнадцать гостей."
        for unsafe in ("на 18 гостей", "на 17 мест", "не на 17 гостей"):
            assert recover(ordered, "Я хочу заказать стол " + unsafe + ".",
                           rescue=False, confidence=.975) is None
        assert recover(ordered, "Я хочу заказать стол на 17 гостей.",
                       rescue=False, confidence=.975) == "Я хочу заказать стол на 17 гостей."
        # Ordinary lexical similarity cannot vouch for a changed count.
        for lang, original, changed in (
            ("en", "We have a table for seventeen visitors.", "We have a table for eighteen visitors."),
            ("en", "We have a table for seventeen visitors.", "We have a table for 18 visitors."),
            ("fr", "Une table pour dix-sept personnes.", "Une table pour dix-huit personnes."),
            ("es", "Una mesa para diecisiete personas.", "Una mesa para 18 personas."),
            ("de", "Ein Tisch für siebzehn Personen.", "Ein Tisch für achtzehn Personen."),
            ("ru", "Нам нужно семнадцать билетов.", "Нам нужно восемнадцать билетов."),
            ("ja", "今日は十七人分の席を予約しました。", "今日は十八人分の席を予約しました。"),
            ("zh", "我们需要预订十七个人的房间。", "我们需要预订十八个人的房间。"),
        ):
            with patch.multiple(s.sess, staff_lang="it", cust_lang=lang):
                assert recover(original, changed, rescue=False, split=5, confidence=.975) is None, lang
        with patch.object(s.sess, "cust_lang", "en"):
            assert recover("For seventeen visitors.", "We have a table for seventeen visitors.")
            assert recover("For 17 visitors.", "We have a table for 17 visitors.")
            repeated = "We have a table for seventeen. Seventeen visitors."
            assert recover(repeated, "We have a table for seventeen visitors.",
                           rescue=False, confidence=.975) == "We have a table for seventeen visitors."
        old = "У меня обычный мог. На 13 дюймов."
        fixed = "У меня обычный макбук на тринадцать дюймов."
        opts = dict(confidence=.975, rescue=False)
        assert recover(old, fixed, **opts) == fixed
        assert recover(old, fixed, split=0, **opts) is None
        assert recover(old, fixed, split=7, **opts) is None
        assert recover(old.replace("мог. На", "маг. MacBook на"), fixed, **opts) == fixed
        assert recover(old.replace("мог. На", "маг. VIP на"), fixed, **opts) is None
        assert recover("Нужен большой кат. На 12 мест.",
                       "Нужен большой катер на двенадцать мест.", **opts)
        assert recover("Заказан стол ви. VIP на 15 гостей.",
                       "Заказан стол виайпи на пятнадцать гостей.", **opts)
        assert recover("Заказан стол ви. GPS на 15 гостей.",
                       "Заказан стол виайпи на пятнадцать гостей.", **opts) is None
        assert recover(old, fixed, **opts, previous=.99) is None
        assert recover(old.replace("мог.", "мог"), fixed, **opts) is None
        assert recover(old, fixed.replace("тринадцать", "четырнадцать"), **opts) is None
        assert recover(old, fixed.replace("макбук", "ноутбук"), **opts) is None
        typo = "У меня Макбук Айер. Air на 13 дюймов."
        whole = "У меня Макбук Air на тринадцать дюймов."
        assert recover(typo, whole, **opts) == whole
        assert recover(typo, whole.replace("Air", "Pro"), **opts) is None
        assert recover(typo, whole.replace("Air ", ""), **opts) is None
        assert recover("У меня Макбук Air. На 13 дюймов.", whole.replace("Air", "Pro"), **opts) is None
        assert recover("У меня Макбук Air. На 13 дюймов.", whole.replace("Air ", ""), **opts) is None
        with patch.object(s.asr, "hybrid_enabled", False):
            assert recover(tail, full) is None and recover(old, fixed, **opts) is None
        with patch.object(s.sess, "mic_profile", "dual_cardioid"):
            assert recover(tail, full) is None and recover(old, fixed, **opts) is None
        with patch.object(s, "overloaded", return_value=True):
            assert recover(tail, full) is None and recover(old, fixed, **opts) is None
        with patch.object(s, "asr_on_card", return_value=False):
            assert recover(tail, full) is None and recover(old, fixed, **opts) is None


if __name__ == "__main__":
    check()
    check_opening()
    check_repeated_join()
    print("test_hybrid_prefix OK")
