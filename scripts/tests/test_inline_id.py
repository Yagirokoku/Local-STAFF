"""Embedded product spelling may survive a known pin. Never promote a language from it."""
import pathlib
import sys
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
from app import server as s
from app.langlock import inline_identifier, script_ok, LOCALE
from app.domainvocab import configured_terms, MAX_TERMS
from app.asr_nemotron import NemotronASR, _Gate


def check():
    n = NemotronASR.__new__(NemotronASR)
    for code, text in [('ru','Мой MacBook Air'),('ru','Это USB-C'),('ja','HDMIポート'),
                       ('ko','새로운 USB-C'),('zh','这台是 USB-C'),('ru','Это Wi‑Fi')]:
        assert inline_identifier(text,code) and not script_ok(text,code)
        n.dialog_languages = ()
        assert not n._script_match(text,code,.99)
        n.dialog_languages = ('ja' if code!='ja' else 'ru',code)
        assert not n._script_match(text,code,.90)
        assert n._script_match(text,code,.99)
        assert not s.latin_intrusion(text,n.dialog_languages)
        assert not s.text_lang_proof(text,code)
    for text in ['MacBook Air','Про screen repairs','Это SSD broken','Это hello world',
                 'Это USB-C macbook screen','Это ABCDEFG','Я AI','Это SSD こんにちは']:
        assert not inline_identifier(text,'ru'), text
    with patch.object(s,'asr',n),patch.object(s.sess,'staff_lang','ja'), \
         patch.object(s.sess,'cust_lang','ru'),patch.object(s,'CUR_ASR_BOOST',False):
        s._asr_currency_words()
        assert n.dialog_languages==('ja','ru')
        s.sess.cust_lang=None
        s._asr_currency_words()
        assert not n.dialog_languages
    # The same token sequence must survive both readers only in a known pin.
    n.lock, n._preview_lock = _Gate(), _Gate()
    n._ensure = lambda: True
    n._sess, n._preview_session = Mock(), Mock()
    n.domain_vocab, n.available = False, True
    n._live_stream = n._live_owner = None
    n.log = Mock()
    n.detect = lambda *a: ('ru',.99)
    pcm = np.ones(16000,'f')
    text = 'Это USB-C'
    result = Mock(text=text, tokens=[Mock(text='USB')])
    n._sess.run.return_value = result
    n._preview_session.stream.return_value.snapshot.return_value = result
    with patch("app.asr_nemotron.decode_p", return_value=.98):
        for known in (False,True):
            n.dialog_languages = ('ja','ru') if known else ()
            assert n.transcribe(pcm,None)[0]==''
            assert n.transcribe(pcm,'ru')[0]==(text if known else '')
            assert n.preview(object(),pcm,'ru',start=True, final=True)[0]==(text if known else '')
    # A mixed-script opening below the identifier threshold stays unread.
    # Only a known GPU hybrid pin may collect more audio before moving on.
    n.hybrid_enabled, n.device = True, "cuda"
    result.text = "У меня MacBook Air"
    with patch("app.asr_nemotron.decode_p", return_value=.94) as confidence:
        def rejected(pin, reason):
            assert not n.transcribe(pcm, pin)[0]
            assert n.empty_reason()[0] == reason
        rejected("ru", "conf_low")
        assert not n.preview(object(), pcm, "ru", start=True, final=True)[0]
        rejected(None, "script_veto")
        n.dialog_languages = ()
        rejected("ru", "script_veto")
        n.dialog_languages = ("ja", "ru")
        n.hybrid_enabled = False
        rejected("ru", "script_veto")
        n.hybrid_enabled, n.device = True, "cpu"
        rejected("ru", "script_veto")
        n.device = "cuda"
        confidence.return_value = .85
        rejected("ru", "script_veto")
        confidence.return_value = .95
        assert n.transcribe(pcm, "ru")[0] == result.text
        # An unfamiliar name can buy time, never permission to bypass the gate.
        for code, opening, continuation in (
                ("ru", "Звоню в Sakura Hotel", ", чтобы перенести бронь на завтра."),
                ("ja", "予約は Blue River Tours", " の受付で明日の朝にお願いします。"),
                ("zh", "我要去 Central Station", " 请问现在还有明天早上的车票吗？"),
                ("ko", "예약은 City Gallery", " 에 전화해서 확인하세요."),
                ("ar", "أريد Green Valley", " لحجز غرفة لمدة أسبوع."),
                ("hi", "मुझे Sunrise Clinic", " का पता बताइए।")):
            result.text = opening
            n.dialog_languages = ("ru" if code == "ja" else "ja", code)
            assert not n._script_match(opening, code, .99)
            rejected(code, "conf_low")
            assert not n.preview(object(), pcm, code, start=True, final=True)[0]
            result.text = opening + continuation
            accepted = n.transcribe(pcm, code)[0]
            assert accepted == result.text and not s.latin_intrusion(accepted, n.dialog_languages)
            assert s.strip_latin_intruders(accepted, n.dialog_languages) == accepted
        n.dialog_languages = ("ja", "ru")
        confidence.return_value = .94
        for sample in ("MacBook Air", "Это foreign words", "У меня SSD こんにちは",
                       "Я Sakura Hotel", "У нас Hello there", "У нас River こんにちは"):
            result.text = sample
            rejected("ru", "script_veto")
    result.text = text
    n.domain_vocab = True
    n.cur_words = ["currency"]
    n.terms_by_language = configured_terms({
        "RU": [" Кьюар ", "Кьюар", "currency", None, 12, "", "x"*33, "bad\nword"],
        "ja": ["テスト"], "de": "ABC", "xx": ["unknown"]}, LOCALE)
    assert n.terms_by_language == {"ru":("Кьюар","currency"),"ja":("テスト",)}
    assert not configured_terms(["test"], LOCALE)
    assert len(configured_terms({"ru":["word"+str(i) for i in range(40)]}, LOCALE)["ru"]) == MAX_TERMS
    with patch("app.asr_nemotron.decode_p", return_value=.98):
        for pair, pin, expected in [
            ((), 'ru', ['currency']), (('ja','ru'),None,['currency']),
            (('ja','ru'),'ru',['currency','Кьюар']), (('ja','ru'),'ja',['currency','テスト'])]:
            n.dialog_languages = pair
            n.transcribe(pcm,pin)
            assert n._sess.run.call_args.kwargs['vocabulary']==expected
        n.domain_vocab=False
        n.transcribe(pcm,'ru')
        assert n._sess.run.call_args.kwargs['vocabulary'] is None
    pair=('ru','ja')
    for term in ['USB-C。','Wi‑Fi','USB‑C','«MacBook»','HDMI、','SSD…']:
        for frame in ('Пожалуйста, проверьте разъём ', 'こちらの製品を確認してください '):
            assert s.strip_latin_intruders(frame+term,pair)==frame+term
    assert s.strip_latin_intruders('Это экран también разбился.',pair)=='Это экран разбился.'
    assert s.latin_intrusion('Это laptop screen broken',pair)


if __name__=='__main__':
    check()
    print('inline_id OK')
