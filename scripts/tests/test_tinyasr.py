"""No model downloads. Exercise the two CPU engines, streamed revisions and the dialog lock."""
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import threading

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import acengine as ac, asr_tiny as tiny, model_trust, mt, server as s, tiny_languages as lang


def performance_detector():
    """Both GPU and CPU placement use the installed detector without a second download."""
    from app.asr_nemotron import NemotronASR
    store = Mock()
    store.path.return_value = Path("models/asr-tinyasr/tinylid.bin")
    audio = np.ones(24000, dtype=np.float32)
    with patch.object(tiny, "core", Mock()) as core:
        detector = core.TinyLid.return_value
        detector.ranked.return_value = [("gu", .97), ("ru", .91), ("ja", .08)]
        for dev in ("cpu", "gpu"):
            engine = NemotronASR.__new__(NemotronASR)
            engine.available, engine.device = True, dev
            engine.lock, engine._lid = threading.RLock(), None
            engine._trust, engine.threads = store, 4
            engine.lid_enabled = False
            assert engine.detect_topk(audio) == [] and engine._lid is None
            engine.lid_enabled = True
            assert not engine.detect_topk(audio, [])
            assert engine.detect(audio, ("ru", "ja")) == ("ru", .91)
            assert engine.detect_topk(audio, ("ru", "ja")) == [("ru", .91), ("ja", .08)]
            assert detector.ranked.call_args.args[1] == ["ru", "ja"]
            assert engine.detect(audio[:1000]) == ("", 0.)
            assert engine.device == dev and engine._lid is detector
        assert core.TinyLid.call_count == 2
        assert core.TinyModel.call_count == 0
        assert store.verify.call_count == 2
        store.verify.assert_called_with(tiny.MODEL_ID, store.path.return_value.parent, directory=True)
    catalog = model_trust.manifest(s.ROOT)
    speech = {r["id"] for r in catalog["artifacts"] if r.get("group") == "asr" and r["kind"] == "files"}
    assert speech == {"asr_nemotron", "asr_tiny"}, speech


def catalog():
    assert not s.text_garbage("မြန်မာနိုင်ငံတွင်") and s.text_garbage("!?" * 8)
    assert s.text_garbage("\u1031" * 7)
    assert len(lang.NEMOTRON) == 17 and len(lang.LANGUAGES) == 73
    assert set(lang.PACK) == set(lang.LANGUAGES) == set(lang.SCRIPTS)
    assert set(lang.LANGUAGES) <= s.LANG_NAMES.keys()
    assert set().union(*lang.SCRIPTS.values()) <= s._SCRIPT_RX.keys()
    art = next(m for m in model_trust.manifest(s.ROOT)["artifacts"] if m["id"] == tiny.MODEL_ID)
    assert art["tier"] == "required" and not art.get("settings_only")
    assert set(art["profiles"]) == {"standard", "cpu"}
    packs = [Path(f["path"]).name for f in art["files"] if f["path"].endswith(".tzf")]
    assert len(packs) == 37 and set(packs) == set(lang.PACK.values())


def translations():
    assert set(lang.INDEX_RETRY_NAMES) == set(lang.LANGUAGES)
    assert lang.EXTENDED.isdisjoint(lang.NEMOTRON)
    model = mt.MT(Path("."), Path("."), None)
    model.model = Path("Index-Translate-2B.gguf")
    model.base, model.state, model._note = "stub", "ok", Mock()
    for code, mixed, fixed in [("ku", "سوپاس", "Spas"), ("el", "Χайρετε", "Χαίρετε"),
                               ("pa", "ਸ਼ੁਕਰੀयਾ", "ਧੰਨਵਾਦ")]:
        model._ask = Mock(side_effect=[mixed, fixed])
        assert model.translate("Thanks.", "en", code, s.LANG_NAMES) == fixed
        assert model._ask.call_count == 2
        assert lang.INDEX_RETRY_NAMES[code] in model._ask.call_args.args[0]
        assert model._wrong_lang("Thanks.", mixed, code)
    assert not lang.mixed_script("Hotel Sakura", "Ξενοδοχείο Sakura", "el")
    assert not lang.mixed_script("Hotel 桜", "Ξενοδοχείο 桜", "el")
    assert not lang.mixed_script("15", "15", "gu")
    assert not lang.mixed_script("Test", "Səhər", "az")
    source = "Please wait at counter 7 for 15 minutes."
    adjacent = "Prosim, počakajte pri pultu 7 15 minut."
    assert not model._confab(source, adjacent, "sl")
    for numbers in ("715", "7 16", "15 7", "7 150", "7.15", "7 15 EUR"):
        assert model._confab(source, adjacent.replace("7 15", numbers), "sl"), numbers
    assert model._confab("The price is 7 or 15 EUR.", adjacent, "sl")
    assert model._confab("Please wait 7–15 minutes.", adjacent, "sl")
    model._ask = Mock(return_value="Σας ευχαριστώ.")
    assert model.translate("Thanks.", "en", "el", s.LANG_NAMES) == "Σας ευχαριστώ."
    assert model._ask.call_count == 1
    model._ask = Mock(side_effect=["Спасибо.", "Привет."])
    assert model.translate("Thanks.", "en", "ru", s.LANG_NAMES) == "Спасибо."
    assert model._ask.call_count == 1


def recognize(engine, native):
    pcm = np.zeros(5 * tiny.SR, dtype=np.float32)
    engine.dialog_languages = ("ja", None)
    engine.english_hints = {"en": ["Sakura Hotel", "Museum"]}
    engine.cur_words = ("Museum", "Yen")
    assert engine.hints("gu") == ["Sakura Hotel", "Museum", "Yen"]
    lid = engine._lid.detect
    rank = engine._lid.ranked
    rank.return_value = [("ja", .96)]
    assert not engine.transcribe(pcm)[0] and engine.empty_reason()[0] == "staff_first"
    assert not engine.suggestions() and set(rank.call_args.args[1]) == set(lang.LANGUAGES)
    rank.side_effect = [[("fr", .55), ("ja", .22), ("de", .14), ("nl", .03)],
                        [("it", .70), ("de", .18), ("ja", .06), ("fr", .05)],
                        [("fr", .51)]]
    lid.return_value = ("it", .70)
    assert not engine.transcribe(pcm)[0] and engine.empty_reason()[0] == "uncertain"
    assert engine.suggestions() == ("it", "fr", "de")
    # A second microphone can reorder suggestions, never decide the first language alone.
    for hint, wanted in [(("fr", .92), ("fr", "it", "de")),
                         (("en", .96), ("en", "it", "fr")),
                         (("en", .77), ("it", "fr", "de")),
                         (("ja", .99), ("it", "fr", "de"))]:
        rank.side_effect = [[("fr", .55), ("ja", .22), ("de", .14)],
                            [("it", .70), ("de", .18), ("fr", .05)], [("fr", .51)]]
        probe = Mock(return_value=tiny.MicEvidence(None, pcm + .03, True))
        with patch.object(engine, "detect", return_value=hint):
            assert not engine.transcribe(pcm, other_mic=probe)[0]
            assert probe.call_count == 1 and engine.empty_reason()[0] == "uncertain"
            assert engine.suggestions() == wanted and not engine.used_other_mic()
            assert engine.dialog_languages == ("ja", None)
    assert engine._shortlist("ja", [("ja", .55), ("de", .44), ("en", .01)]) == ("de",)
    native.TinyModel.assert_not_called()
    rank.side_effect = [[("fr", .65), ("it", .18)], [("fr", .52), ("de", .24)], [("nl", .42)]]
    assert not engine.identify(pcm, ("ja", None))[0]
    assert engine.suggestions() == ("fr", "de", "nl")
    rank.side_effect = [[("fr", .85)], [("fr", .76)]]
    assert engine.identify(pcm, ("ja", None)) == ("fr", .85)
    rank.side_effect = None
    rank.return_value = [("fr", .94)]
    lid.return_value = ("fr", .94)
    model = native.TinyModel.return_value
    model.languages.return_value = list(lang.LANGUAGES) + list(lang.DECODER.values())
    rank.side_effect = [[("fr", .35), ("it", .32)], [("fr", .86)]]
    model.recognize.return_value = ("Bonjour", .72)
    assert not engine.transcribe(pcm)[0] and engine.empty_reason()[0] == "weak_text"
    rank.side_effect = None
    model.recognize.return_value = ("Bonjour", .61)
    assert not engine.transcribe(pcm)[0] and engine.empty_reason()[0] == "weak_text"
    model.recognize.return_value = ("Bonjour", .99)
    assert engine.transcribe(pcm) == ("Bonjour", "fr", .94)
    assert engine.dialog_languages == ("ja", None)  # only a final, accepted server turn can lock
    engine.dialog_languages = ("ja", "fr")
    assert engine.transcribe(pcm, "ja")[0] == ""
    assert engine.empty_reason()[0] == "mismatch" and not engine.suggestions()
    calls = rank.call_count
    assert lid.call_args.args[1] == ["ja", "fr"]
    assert engine.transcribe(pcm, "sk")[0] == "" and engine.empty_reason()[0] == "pin"
    lid.return_value = ("de", .99)  # even a broken native implementation cannot add a third language
    assert engine.transcribe(pcm)[0] == ""
    lid.return_value = ("fr", .93)
    model.recognize.return_value = ("Bonjour", .1)
    assert not engine.transcribe(pcm)[0] and engine.empty_reason()[0] == "weak_text"
    setup = engine._preview_setup(pcm, ("ja", "fr"))
    assert setup[0] == "fr" and model.stream.call_args.args[1] == model.recognize.call_args.args[2]
    assert rank.call_count == calls
    assert all(call.args[1] == ["ja", "fr"] for call in lid.call_args_list[-3:])
    # A quiet fixed-pair reply may be corrected only with stronger,
    # consistent acoustic evidence. Never add a language or relabel a draft.
    pair = ("ja", "fr")
    lid.side_effect = [("fr", .21), ("ja", .63), ("ja", .37)]
    assert engine.identify(pcm, pair) == ("ja", .63)
    lid.side_effect = [("fr", .21), ("ja", .63), ("fr", .55)]
    assert engine.identify(pcm, pair) == ("fr", .21)
    lid.side_effect = [("fr", .21)]
    assert engine.identify(pcm, pair, preview=True) == ("fr", .21)
    lid.side_effect = [("fr", .89)]
    assert engine.identify(pcm, pair) == ("fr", .89)
    assert not engine.suggestions()
    assert all(call.args[1] == list(pair) for call in lid.call_args_list[-8:])
    lid.side_effect = None
    engine.prepare("ru", "en", "ja", "zh")
    assert len(engine._cache) == 2
    assert native.TinyModel.call_count == 4  # shared Russian/English file opened only once


def mic_checks(engine):
    a = np.full(3 * tiny.SR, .01, "f")
    b = np.full_like(a, .07)
    read = Mock(return_value=("Bonjour", .97))
    pair = engine.dialog_languages = ("ja", "fr")
    probe = Mock(return_value=tiny.MicEvidence("fr", b, False))

    def run(views, expected, *, pin=None, audio=a):
        read.reset_mock()
        with patch.object(engine, "detect", side_effect=views):
            result = engine.transcribe(audio, pin, other_mic=probe)
        assert result[1] == expected, result
        assert read.call_count == int(bool(expected))
        return result

    with patch.object(engine, "_model", return_value=SimpleNamespace(recognize=read)):
        run([("ja", .91)], "ja")
        run([("ja", .53)], "ja", pin="ja")
        run([("ja", .53)], None, pin="fr")
        run([("ja", .53)], "ja", audio=a[:tiny.SR])
        engine.dialog_languages = ("ja", "ja")
        run([("ja", .53)], "ja")
        engine.dialog_languages = ("ja", None)
        with patch.object(engine, "identify", return_value=("ja", .22)):
            run([], None)
        probe.assert_not_called()
        engine.dialog_languages = pair
        assert run([("ja", .53), ("fr", .94)], "fr")[2] == .94
        assert read.call_args.args[0] is b and engine.used_other_mic()
        run([("ja", .53), ("fr", .68)], "ja")
        assert read.call_args.args[0] is a and not engine.used_other_mic()
        run([("ja", .53), ("ja", .94)], "ja")
        run([("fr", .01), ("fr", .94)], "fr")
        run([("ja", .01), ("fr", .42)], None)
        assert not engine.used_other_mic()
        probe.return_value = tiny.MicEvidence("fr", b, True)
        weak = [("ja", .14), ("ja", .13)]
        run(weak + [("fr", .96), ("ja", .95)], "ja")
        run(weak + [("fr", .79)], "ja")
        run(weak + [("fr", .95), ("fr", .09)], "fr")
        assert read.call_args.args[0] is b
        long = np.tile(a, 4)
        probe.return_value = tiny.MicEvidence("fr", np.tile(b, 4), True)
        run(weak + [("fr", .92), ("fr", .40), ("ja", .92)], "ja", audio=long)
        run(weak + [("fr", .92), ("fr", .40), ("fr", .91), ("ja", .91)], "ja", audio=long)
        assert read.call_args.args[0] is long
        probe.return_value = tiny.MicEvidence("fr", np.tile(b, 4), False, True)
        # A stronger reading on the second input is insufficient by itself.
        run([("ja", .72), ("fr", .95), ("fr", .21)], "ja", audio=long)
        run([("ja", .72), ("fr", .95), ("fr", .52), ("ja", .97)], "ja", audio=long)
        long_views = [("ja", .72), ("fr", .95), ("fr", .52), ("fr", .94), ("fr", .33)]
        run(long_views, "fr", audio=long)
        assert engine.used_other_mic()
        probe.return_value = tiny.MicEvidence("fr", np.tile(b, 6), False, True)
        run(long_views + [("ja", .92)], "ja", audio=np.tile(a, 6))
        assert engine.dialog_languages == pair and not engine.suggestions()
        probe.side_effect = RuntimeError("input closed")
        run([("ja", .53)], "ja")
        assert not engine.used_other_mic()


def mic_position():
    for swapped in (False, True):
        for gain in (-12., 0., 12.):
            sign = -1 if swapped else 1
            side = "a" if swapped else "b"
            e = ac.PairEngine()
            e.set_profile("dual_omni")
            e.sync_reliable = lambda *a: True
            e.input_processing = lambda t: {}
            e.evidence = lambda *a: (side, .75, "win")
            e.isolation = lambda *a: {"code": "penetration"}
            for i in range(9):
                w = [0]*32
                w[ac.DONE], w[ac.D], w[ac.TMID] = True, gain - 7*sign, i + .25
                e._w.append(w)
            assert e.language_side(0., 7., 9.) is None
            e._refs.append((gain-7*sign, 0., 0., "client", .2, side))
            assert e.language_side(0., 7., 9.) is None
            e._refs.append((gain+7*sign, 0., 0., "staff", .6, "b" if swapped else "a"))
            assert e.language_side(0., 7., 9.) == side
            for k in (ac.CLIPA, ac.CLIPB, ac.GAPA, ac.GAPB, ac.LOSSA, ac.LOSSB, ac.D):
                e._w[-1][k] = gain + 7*sign if k == ac.D else 1
                assert e.language_side(0., 7., 9.) is None
                e._w[-1][k] = gain - 7*sign if k == ac.D else 0
            e.isolation = lambda *a: {"code": "two-voices"}
            assert e.language_side(0., 7., 9.) is None
            e.evidence = lambda *a: (None, 0., "two-voices")
            assert e.language_side(0., 4., 9., verify_tail=True) == side
            assert e.language_side(0., 8., 9., verify_tail=True) is None
            e._w[-1][ac.D] = gain + 8*sign
            assert e.language_side(0., 4., 9., verify_tail=True) is None
            e._refs.clear()
            e.evidence = lambda *a: ("a", .71, "win")
            assert e.language_side(0., 7., 9., opening=True) is None
            e.sync_reliable = lambda *a: False
            assert e.language_side(0., 7., 9., opening=True) is None


def aligned_input(engine):
    ch = s.Channel.__new__(s.Channel)
    ch.shared = ch._own = True
    ch.aux, ch.ac = object(), Mock()
    ch._aux_owned = ch._cpu_restored = ch.rec_blocks = ch.quiet_rescued = False
    ch._skip_spans = []
    ch._turn_blk_src, ch.utt_id = "a", "id"
    ch._alock, ch._owner_live = threading.Lock(), lambda: True
    ch._coord_ready, ch._src_horizon = lambda _: True, lambda _, t: (t, False)
    ch.turn_cap = 12.
    ch.buf_pre = 3
    ch._buf_t = [None]*3 + [12.+(i+1)*.032 for i in range(97)]
    ch._apcm = [(i, 12.+(i-2)*.032, np.full(512, .06, "f"), -30.) for i in range(100)]
    ch.ac.language_side.return_value = "b"
    ch.ac.role_for_side.return_value = "client"
    pair = engine.dialog_languages = ("ja", "fr")
    state = SimpleNamespace(staff_lang="ja", cust_lang="fr", lang_rev=3, mic_profile="dual_omni",
                            dropped=set(), dialog_state="open", lang_mode="manual")
    a = np.full(51200, .01, "f")
    probe = lambda: ch._tiny_other_mic(a, pair, "ja", .53)
    with patch.multiple(s, sess=state, EXEC_MODE="cpu", asr=engine):
        assert probe().language == "fr" and not probe().opening
        assert ch._tiny_other_mic(a[:-512], pair, "ja", .53) is None
        assert ch._tiny_other_mic(a, pair, "fr", .53) is None
        assert ch._tiny_other_mic(a, ("ja","de"), "ja", .53) is None
        for key, invalid in (("_own", False), ("_aux_owned", True), ("quiet_rescued", True),
                             ("_turn_blk_src", "b"), ("_skip_spans", [1]), ("_cpu_restored", 2),
                             ("_owner_live", lambda: False), ("aux", None)):
            with patch.object(ch, key, invalid):
                assert probe() is None, key
        seq,t,x,db = ch._apcm[20]
        for wrong in ((seq+1,t,x,db), (seq,t+.03,x,db), (seq,t,x[2:],db),
                      (seq,t,x*20,db), (seq,t,x*np.nan,db)):
            ch._apcm[20] = wrong
            assert probe() is None
        ch._apcm[20] = seq,t,x,db
        state.dropped.add("id")
        assert probe() is None
        state.dropped.clear()
        state.dialog_state = "wait_client"
        assert probe() is None
        assert ch._tiny_other_mic(a, pair, "ja", .1).opening
        state.lang_mode = "auto"
        assert ch._tiny_other_mic(a, pair, "ja", .1) is None
        state.cust_lang = None
        assert ch._tiny_other_mic(a, ("ja", None), "ja", .12) is None
        hint = ch._tiny_other_mic(a, ("ja", None), None, .74)
        assert hint.opening and hint.language is None
        state.dialog_state = "open"
        assert ch._tiny_other_mic(a, ("ja", None), None, .74) is None
        state.cust_lang = "fr"
        read = Mock(return_value=("Bonjour", .97))
        with patch.object(engine, "_model", return_value=SimpleNamespace(recognize=read)), \
                patch.object(engine, "detect", side_effect=[("ja", .53), ("fr", .94)]), \
                patch.object(s, "_dump_asr"), patch.object(s, "_feed_note"):
            assert ch._finish_tail(a, a) == ("Bonjour", "fr", .94)
        assert ch._tiny_assisted and read.call_count == 1
        assert np.all(read.call_args.args[0] == .06)
        ch._soft_pair_teach("client", "fr", .94, None)
        ch.ac.add_reference.assert_not_called()
        ch.ac.learn_offset.assert_not_called()


def mic_boundary():
    e = ac.PairEngine()
    e.set_profile("dual_omni")
    e.sync_reliable = lambda *a: True
    e.input_processing = lambda t: {}
    for j in range(16):
        w = [0]*32
        w[ac.DONE], w[ac.D], w[ac.TMID] = True, 4. if j < 8 else 20., j*.5+.25
        e._w.append(w)
    sides = lambda: e.handoff_sides(0., 4., 7.5)
    e.evidence = lambda a,b: ("b" if b < 4. else "a", .71, "win")
    assert sides() == ("b", "a")  # gain offset on A, both medians positive
    for k in (ac.GAPA, ac.GAPB, ac.CLIPA, ac.CLIPB, ac.LOSSA, ac.LOSSB):
        e._w[6][k] = 1
        assert sides() is None
        e._w[6][k] = 0
    with patch.object(e, "sync_reliable", return_value=False):
        assert sides() is None
    with patch.object(e, "input_processing", return_value={"b": {"penalty_db": 4.}}):
        assert sides() is None
    with patch.object(e, "evidence", return_value=("b", .75, "win")):
        assert sides() is None
    for w in e._w:
        w[ac.D] = -w[ac.D]
    e.evidence = lambda a,b: ("a" if b < 4. else "b", .75, "win")
    assert sides() == ("a", "b")
    for w in e._w:
        w[ac.D] *= .5
    assert sides() is None
    earlier = np.full(200*512, .009, "f")
    later = earlier.copy()
    earlier[:125*512] = .11
    later[94*512:] = .09
    stop, begin = e.handoff_edges(earlier, later, 100)
    assert 0 < begin <= 94 < 100 < 125 <= stop <= begin+62
    assert e.handoff_edges(earlier, later, 45) is None
    assert e.handoff_edges(earlier, later[:-512], 100) is None
    assert e.handoff_edges(earlier, earlier, 100) is None

    # The far microphone can fall below VAD at the boundary, even though
    # both inputs delivered every frame. This is distinct from a capture gap.
    for profile in ("dual_omni", "dual_cardioid"):
        e = ac.PairEngine()
        e.set_profile(profile)
        e.sync_reliable = lambda *a: True
        e.input_processing = lambda t: {}
        e.evidence = lambda a,b: ("b" if b < 4. else "a", .71, "win")
        for j in range(15):
            w = [0]*32
            w[ac.FRA], w[ac.FRB], w[ac.TMID] = 16, 16, j*.5+.25
            w[ac.LEVA], w[ac.LEVB] = (-34., -26.) if j < 8 else (-22., -31.)
            w[ac.VOA], w[ac.VOB] = 12, 0 if j == 8 or profile == "dual_cardioid" and j > 8 else 12
            w[ac.DONE] = bool(w[ac.VOB])
            w[ac.D] = w[ac.LEVA]-w[ac.LEVB] if w[ac.DONE] else None
            e._w.append(w)
        assert e.handoff_transition(0., 7.5) == 4.
        assert e.handoff_sides(0., 4., 7.5) == ("b", "a")
        e._w[8][ac.GAPB] = 1
        assert e.handoff_sides(0., 4., 7.5) is None
        assert e.handoff_transition(0., 7.5) is None


def mic_handoff(engine):
    ch = s.Channel.__new__(s.Channel)
    ch.turn_cap, ch.utt_id, ch._turn_blk_src = 10., "sample", "a"
    ch.quiet_rescued, ch.buf_pre, ch._cpu_caption_role = False, 0, None
    ch._buf_t = [10.+(j+1)*.032 for j in range(220)]
    ch.buf = [np.full(512, .012, "f") for _ in ch._buf_t]
    ch.buf_n = 512*len(ch.buf)
    ch.ac = Mock(spec=ac.PairEngine)
    ch.ac.profile = "dual_omni"
    ch.ac.handoff_transition.return_value = 14.
    ch.ac.last_window_t.return_value = 16.75
    ch.ac.handoff_sides.return_value = ("b", "a")
    ch.ac.handoff_edges.return_value = (139, 118)
    ch._role_for_input = {"a": "staff", "b": "client"}.__getitem__
    ch._cpu_caption_ready = lambda: True
    ch._tiny_aligned = lambda side: np.full(ch.buf_n, .06, "f")
    ch._asr_pin = Mock(return_value=("Bonjour", "fr", .95))
    ch._split_voice_buffer = Mock()
    pair = ("ja", "fr")
    state = SimpleNamespace(staff_lang="ja", cust_lang="fr", dialog_state="open", mic_profile="dual_omni")
    def check(*scores):
        tr = tiny.TinyPreview(engine, "key", pair)
        with patch.object(engine, "detect", side_effect=scores):
            return ch._tiny_handoff(tr)
    with patch.multiple(s, sess=state, asr=engine), patch.object(s._HybridTurn, "identity", return_value="key"):
        ok = (("ja", .96), ("ja", .13), ("fr", .93))
        # One speaker moving. A later window cannot retry the same change.
        tr = tiny.TinyPreview(engine, "key", pair)
        with patch.object(engine, "detect", return_value=("fr", .95)) as lid:
            assert not ch._tiny_handoff(tr)
            ch.ac.last_window_t.return_value += .5
            assert not ch._tiny_handoff(tr)
            assert lid.call_count == 1
        assert not check(("ja", .54))
        assert not check(ok[0], ("ja", .93))
        assert not check(*ok[:2], ("fr", .46))
        with patch.object(ch, "_cpu_caption_role", "staff"):
            assert not check()
        with patch.object(ch, "_turn_blk_src", "b"):
            assert not check()
        with patch.object(ch, "_tiny_aligned", return_value=None):
            assert not check()
        ch._asr_pin.assert_not_called()
        with patch.object(ch, "_cpu_caption_ready", return_value=False):
            assert not check(*ok)
        with patch.object(s._HybridTurn, "identity", return_value="stopped"):
            assert not check(*ok)
        ch._split_voice_buffer.assert_not_called()
        assert check(*ok)
        head, lang = ch._asr_pin.call_args.args
        assert lang == "fr" and head.size == 139*512 and np.all(head == .06)
        ch._split_voice_buffer.assert_called_once_with(118, first=("Bonjour", "fr", .95, ch._buf_t[138]))


def revisions():
    eng, stream = Mock(), Mock()
    future = Future()
    eng.preview_setup.return_value = future
    stream.submit.return_value = True
    stream.poll.side_effect = [None, ("two rooms", .8), ("one room", .87)]
    buf = [np.zeros(512, "f") for _ in range(34)]
    window = lambda b, i, j: np.concatenate(b[i:j])
    t = tiny.TinyPreview(eng, "turn", ("ja", "en"))
    assert t.tick(buf, window) is None and t.future is future
    assert t.tick(buf, window) is None and eng.preview_setup.call_count == 1
    future.set_result(("en", .95, stream))
    assert t.tick(buf, window) is None and t.busy
    buf.extend(np.ones(512, "f") for _ in range(6))
    assert t.tick(buf, window) is None and stream.submit.call_count == 1
    assert t.tick(buf, window) == ("two rooms", .8)
    assert [len(c.args[0]) for c in stream.submit.call_args_list] == [34 * 512, 6 * 512]
    assert t.tick(buf, window) == ("one room", .87)
    assert t.matches(buf)
    buf[0] = buf[0].copy()
    assert not t.matches(buf)
    t.close()
    assert t.stream is t.buf is t.future is None


def priorities(engine):
    defaults = lang.CUSTOMER_ORDER
    assert defaults[:4] == ("en", "zh", "hi", "es")
    assert len(defaults) == len(set(defaults)) == 73 and set(defaults) == set(lang.LANGUAGES)
    assert len(set(defaults) & set(lang.NEMOTRON)) == 17
    weights = tiny.customer_weights()
    assert all(weights[a] > weights[b] for a, b in zip(defaults, defaults[1:]))
    assert weights[defaults[-1]] == 1. and max(weights.values()) <= 3.5
    for invalid in (None, [], "en", [defaults[0]] * 73, list(defaults[:-1]) + [{}],
                    [*defaults[:-1], "bogus"], {"en": 10000}):
        assert tiny.customer_weights(invalid) == weights
    reverse = tiny.customer_weights(list(reversed(defaults)))
    assert list(reverse)[0] == "is" and reverse["en"] == 1.
    pcm = np.zeros(4 * tiny.SR, "f")
    pair = ("ja", None)
    try:
        with patch.object(engine._lid, "ranked") as ranked, patch.object(engine, "detect") as det:
            # Rank should break a close tie in suggestions, never override a clear reading.
            for w, top in [(weights, "en"), (reverse, "is")]:
                engine.customer_weights = w
                assert engine._shortlist("ja", [("en", .44), ("is", .44), ("ja", .12)])[0] == top
                for code in ("is", "ja", "en"):
                    ranked.side_effect = [[(code, .96)]]
                    assert engine.identify(pcm, pair)[0] == code
                    assert not engine._last.ranked_opening
                ranked.side_effect = [[("is", .70), ("en", .18)], [("is", .66), ("en", .22)], [("is", .65)]]
                det.return_value = ("is", .56)
                code, score = engine.identify(pcm, pair)
                assert code == ("is" if top == "is" else None) and score == .70
                assert engine._last.ranked_opening == (top == "is")
            # With the same padded waveform only sustained speech can qualify.
            audio = np.zeros(tiny.SR * 6, "f")
            for seconds, expected in ((.5, None), (2.5, None), (5., "is")):
                ranked.side_effect = [[("is", .55), ("en", .15)], [("is", .54), ("en", .18)], [("is", .64)]]
                det.return_value = ("is", .45)
                assert engine.identify(audio, pair, voiced_seconds=seconds)[0] == expected
            # A complete turn may have a measured speech duration even when
            # there is no second capture available for cross-checking.
            with patch.object(s, "asr", engine), patch.object(engine, "_model") as model:
                model.return_value.recognize.return_value = ("Takk fyrir", .97)
                engine.dialog_languages = pair
                for seconds, expected in ((0., None), (5., "is")):
                    ranked.side_effect = [[("is", .55), ("en", .15)], [("is", .54), ("en", .18)], [("is", .64)]]
                    assert s._asr_tr(audio, None, voiced_seconds=seconds)[1] == expected
            for alt, early, high in [("en", "is", "is"), ("is", "ja", "is"), ("is", "is", "en")]:
                ranked.side_effect = [[("is", .70), ("en", .18)], [(alt, .66), ("en", .22)], [(high, .75)]]
                det.return_value = (early, .56)
                assert engine.identify(pcm, pair)[0] is None
            ranked.side_effect = [[("is", .70), ("en", .18)], [("is", .66), ("en", .22)], [("is", .75)]]
            det.return_value = ("is", .56)
            engine.dialog_languages = pair
            with patch.object(engine, "_model") as model:
                model.return_value.recognize.return_value = ("Takk", .79)
                assert not engine.transcribe(pcm)[0] and engine.empty_reason()[0] == "weak_text"
            ranked.reset_mock()
            det.return_value = ("en", .68)
            assert engine.identify(pcm, ("ja", "en")) == ("en", .68)
            assert engine.identify(pcm, pair, preview=True)[0] is None
            ranked.assert_not_called()
    finally:
        engine.customer_weights = weights


def order_settings():
    import asyncio
    import json
    import tempfile

    def post(data, origin="http://127.0.0.1:8756", mark="customer-order"):
        async def recv():
            return dict(type="http.request", body=json.dumps(data).encode())
        headers = {"host": "127.0.0.1:8756", "content-type": "application/json",
                   "x-localstaff": mark, "origin": origin}
        req = s.Request({"type": "http", "scheme": "http", "path": "/api/customer-order",
                         "method": "POST", "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}, recv)
        return asyncio.run(s.customer_order_settings(req)).status_code

    with tempfile.TemporaryDirectory() as d, patch.object(s, "_order_path", Path(d)/"order.json"):
        order = list(reversed(lang.CUSTOMER_ORDER))
        assert not s._read_customer_order()
        assert post(order, origin="http://other.invalid") == post(order, mark="") == 403
        assert post(order[:17]) == post(order[:-1]+["other"]) == post(order[:-1]+[order[0]]) == 422
        assert post({"text": "ignored"}) == post([[1]] * len(order)) == 422
        assert post("x" * 1024) == 413 and not s._order_path.exists()
        assert post(order) == 204 and s._read_customer_order() == order
        assert json.loads(s._order_path.read_bytes()) == order
        with patch.object(s.sess, "active", True):
            assert post([]) == 409
        with patch.object(s.os, "replace", side_effect=OSError):
            assert post([]) == 500
        assert s._read_customer_order() == order and list(Path(d).iterdir()) == [s._order_path]
        assert post([]) == 204 and not s._read_customer_order()
        for raw in (b'incomplete', b'["en","en"]', b' ' * 1025, bytes([255])):
            s._order_path.write_bytes(raw)
            assert not s._read_customer_order()


def retry_opening(engine):
    pcm = np.ones(3 * s.SR, "f")
    # Both Stop and a quiet restart invalidate the pending audio, even if the
    # manual language is kept. Run the real cleanup independently of the mock.
    session = s.Session()
    for keep in (False, True):
        session.tiny_opening = s._TinyOpening("pending", session.epoch, 0, "ja", engine,
                                             1., pcm, 3., 0., "en")
        session.lang_suggestions = ("en",)
        session.clear(keep_cust=keep)
        assert session.tiny_opening is None and not session.lang_suggestions
    for case in ("ok", "changed", "timeout", "no_choices", "staff", "close", "replaced", "late",
                 "weak", "gap", "obsolete", "partial", "newer", "expired_pending"):
        hub = Mock()
        state = SimpleNamespace(active=True, epoch=11, lang_rev=4, lock=threading.RLock(),
                                staff_lang="ja", cust_lang=None, lang_mode="auto", cust_lang_pending=None,
                                dialog_state="wait_client", lang_suggestions=(), final_ids=set(),
                                tiny_opening=None, dropped=set(), anglicisms=SimpleNamespace(hints={}), currency="JPY")
        ch = s.Channel.__new__(s.Channel)
        ch.epoch, ch.utt_id, ch._owner_live = 11, "turn", lambda: state.active
        ch._tref, ch._sp_snap, ch.speaking, ch.voiced_n = 19., (), False, 90
        ch._drop_tail = object()
        ch._last_entry = None
        def commit(text, iso, prob, role, audio, dur, spans):
            assert role == "client" and iso == "en" and text and dur >= 2.5
            assert np.array_equal(audio, pcm) and ch._tref == 19. and ch._drop_tail is None
            ch._last_entry = {"id": ch.utt_id, "role": role}
            state.dialog_state = "open"
        ch.finish_utt = Mock(side_effect=commit)
        with patch.multiple(s, sess=state, EXEC_MODE="cpu", asr=engine, hub=hub, _model_selection={},
                            hint_save=Mock(), retranslate=Mock(), notice=Mock()):
            engine._empty("uncertain")
            engine._last.suggestions = ("en", "fr")
            with patch.object(s, "_asr_tr", return_value=("", None, 0.)):
                ch._asr_pin(pcm, None, other_mic=None if case == "partial" else Mock())
            held = state.tiny_opening
            assert (held is None) == (case == "partial")
            if held is not None:
                assert not np.shares_memory(pcm, held.pcm)
            assert hub.broadcast.call_args.args[0]["turn"] == ch.utt_id
            assert "pcm" not in hub.broadcast.call_args.args[0]
            command = dict(cmd="cust_lang", lang="en", session=11, rev=4, turn="turn")
            if case in ("timeout", "no_choices"):
                if case == "no_choices":
                    state.lang_suggestions = ()
                state.tiny_opening = held._replace(expires=0.)
                ch._retry_tiny_opening()
            if case == "gap":
                ch._forget_tiny_opening()
            if case == "obsolete":
                s.handle_cmd(dict(command, session=10))
                s.handle_cmd(dict(command, rev=3))
                assert state.tiny_opening is held and not state.cust_lang
                continue
            if case == "newer":
                command["turn"] = "older"
            s.handle_cmd(command)
            if case in ("timeout", "no_choices", "partial", "gap", "newer"):
                assert state.tiny_opening is None and hub.broadcast.call_args.args[0]["repeat"]
                continue
            assert state.tiny_opening.chosen == "en"
            if case == "close":
                state.dropped.add(ch.utt_id)
            if case == "changed":
                state.lang_rev += 1
            if case == "replaced":
                state.tiny_opening = state.tiny_opening._replace(engine=None)
            if case == "expired_pending":
                state.tiny_opening = state.tiny_opening._replace(expires=0.)
            def decode(audio, pin):
                assert pin == "en" and state.tiny_opening is None
                if case == "late":
                    state.epoch += 1
                    state.active = False
                if case == "staff":
                    return "はい", "ja", .99
                if case == "weak":
                    return "", None, 0.
                return "Thanks for your help.", "en", .96
            ch._asr_pin = Mock(side_effect=decode)
            ch._tref = 29.
            ch._retry_tiny_opening()
            ch._retry_tiny_opening()
            assert not state.tiny_opening and ch._tref == 29.
            assert ch.finish_utt.call_count == int(case == "ok")
            phases = [c.args[0]["phase"] for c in hub.broadcast.call_args_list
                      if c.args[0]["type"] == "first_retry"]
            if case == "ok":
                assert phases == ["reading", "done"] and ch._asr_pin.call_count == 1
            elif case in ("staff", "weak"):
                assert phases == ["reading", "repeat"]
            elif case == "late":
                assert phases == ["reading"]
            else:
                assert not ch._asr_pin.called and "done" not in phases


def session(engine):
    hub = Mock()
    state = SimpleNamespace(active=True, epoch=11, lang_rev=4, lock=threading.RLock(),
                            staff_lang="ja", cust_lang=None, lang_mode="auto", cust_lang_pending=None,
                            anglicisms=SimpleNamespace(hints={}), currency="JPY", dropped=set())
    with patch.multiple(s, sess=state, EXEC_MODE="cpu", asr=engine, hub=hub,
                        _model_selection={}, hint_save=Mock(), retranslate=Mock(), notice=Mock()):
        assert not s._language_locked() and not s._manual_cpu() and len(s.supported_langs()) == 73
        assert s.norm_lang("uk") == "uk"
        for code, sample in [("uz", "Oʻzbekcha"), ("az", "Səhər"), ("ba", "Башҡортса")]:
            state.staff_lang = code
            assert s._staff_source_ok(sample, code)
            assert not s._staff_source_ok("明日の朝", code)
        state.staff_lang = "ja"
        ch = s.Channel.__new__(s.Channel)
        ch.epoch, ch.utt_id, ch._owner_live = 11, "turn", lambda: True
        engine._empty("uncertain")
        engine._last.suggestions = ("gu", "hi", "ta")
        with patch.object(s, "_asr_tr", return_value=("", None, 0.)):
            for _ in range(2):
                ch._asr_pin(np.zeros(s.SR * 3, "f"), None)
        assert [c.args[0]["type"] for c in hub.broadcast.call_args_list] == ["language_uncertain"]
        assert state.lang_suggestions == ("gu", "hi", "ta")
        assert hub.broadcast.call_args.args[0]["suggestions"] == state.lang_suggestions
        assert state.cust_lang is None and not s._language_locked()
        # The acoustic pass may be usable while the dialog refuses a short first
        # turn. Keep its ranked choices across workers, without auto-selecting.
        hub.reset_mock()
        state.dialog_state = "wait_client"
        state.short_drops = 0
        other = s.Channel.__new__(s.Channel)
        other.epoch, other.utt_id, other.role = 11, "final", "client"
        other._stage_mark, other._owner_live = Mock(), lambda: True
        engine._last.suggestions = ("es", "pt")
        state.lang_suggestions = ()
        with patch.object(s, "_asr_tr", return_value=("Buenos días", "es", .88)), \
             patch.object(s, "text_lang_proof", return_value=0.), \
             patch.object(s, "PIN_LOCK_S", 2.5), patch.object(s, "dlg_log"):
            result = other._asr_pin(np.zeros(s.SR * 2, "f"), None)
            assert result[1] == "es" and not hub.broadcast.called
            engine._last.suggestions = ("fr",)
            other.finish_utt(*result, dur=2.0)
            assert state.lang_suggestions == ("es", "pt") and state.cust_lang is None
            assert [c.args[0]["type"] for c in hub.broadcast.call_args_list] == [
                "language_uncertain", "dropped"]
            state.dropped.add("final")
            other._tiny_asked = False
            other.finish_utt(*result, dur=2.0)
            assert hub.broadcast.call_args.args[0]["type"] == "dropped"
            assert sum(c.args[0]["type"] == "language_uncertain" for c in hub.broadcast.call_args_list) == 1

        s.handle_cmd({"cmd": "cust_lang", "lang": "gu"})
        assert s._language_locked() and state.lang_mode == "manual" and not state.lang_suggestions
        assert engine.dialog_languages == ("ja", "gu")
        rev = state.lang_rev
        for code in ["", "fr", "en"]:
            s.handle_cmd({"cmd": "cust_lang", "lang": code})
            assert state.cust_lang == "gu" and state.lang_rev == rev
            assert hub.broadcast.call_args.args[0]["locked"]
        s.handle_cmd({"cmd": "staff_lang", "lang": "de"})
        assert state.staff_lang == "ja"
        state.lang_mode = "auto"
        s.handle_cmd({"cmd": "cust_lang", "lang": "ru"})
        assert state.cust_lang == "gu" and s._language_locked()
        state.active = False
        assert not s._language_locked()
        s.handle_cmd({"cmd": "cust_lang", "lang": ""})
        assert engine.dialog_languages == ("ja", None)
        s.asr = object()
        assert s._manual_cpu() and len(s.supported_langs()) == 17 and not s.norm_lang("uk")
        s.handle_cmd({"cmd": "cust_lang", "lang": "gu"})
        assert state.cust_lang is None
        s.EXEC_MODE = "standard"
        assert not s._manual_cpu() and len(s.supported_langs()) == 17


if __name__ == "__main__":
    catalog()
    performance_detector()
    translations()
    revisions()
    order_settings()
    with patch.object(tiny, "core", Mock()) as core:
        store = Mock()
        store.path.return_value = Path("models") / "tinylid.bin"
        engine = tiny.TinyASR(12, store=store)
        try:
            recognize(engine, core)
            mic_checks(engine)
            mic_position()
            mic_boundary()
            mic_handoff(engine)
            aligned_input(engine)
            session(engine)
            priorities(engine)
            retry_opening(engine)
        finally:
            engine.shutdown()
        assert engine._closed and not engine._cache
    print("TinyASR languages, first-turn uncertainty, fixed pair and revisions OK")
