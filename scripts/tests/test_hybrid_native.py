"""Rust must agree with Unicode SequenceMatcher and abstain on ambiguous gaps."""
import difflib
import itertools
import random
import sys
import unittest
from threading import Event
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.audio_core import core
from app import acengine
from app import asr_nemotron as ne, server as s


NEGATIVE_EDITS = {
    "ar": ("الرجاء", "لا", "تدفع اليوم", ""),
    "cs": ("Prosím", "nikdy", "neplaťte předem.", ""),
    "de": ("Bitte heute", "nicht", "bezahlen.", ""),
    "en": ("There is no fee. Please", "do not", "pay today.", ""),
    "es": ("Por favor,", "no", "pague hoy.", ""),
    "fr": ("Merci de", "ne pas", "payer maintenant.", ""),
    "hi": ("कृपया भुगतान", "मत", "कीजिए।", ""),
    "it": ("Per favore,", "non", "paghi oggi.", ""),
    "ja": ("手数料はありません。返金でき", "ません", "。", "ます"),
    "ko": ("지금은 결제가", "안", "될 거예요.", ""),
    "nl": ("U hoeft nu", "niet", "te betalen.", ""),
    "pl": ("Proszę", "nie", "płacić dzisiaj.", ""),
    "pt": ("Por favor,", "não", "pague hoje.", ""),
    "ru": ("Мы не берём комиссию. Сегодня", "не", "платите.", ""),
    "tr": ("Lütfen", "asla", "ödeme yapmayın.", ""),
    "vi": ("Xin vui lòng", "không", "thanh toán hôm nay.", ""),
    "zh": ("这里现在", "不", "需要付款。", ""),
}


class Polarity(unittest.TestCase):
    @staticmethod
    def lines(code):
        head, word, tail, alternate = NEGATIVE_EDITS[code]
        join = ('' if code in ('ja','zh') else ' ').join
        text = join((head, word, tail))
        other = join(w for w in (head, alternate, tail) if w)
        return text, other

    def test_one_unambiguous_edit_in_the_right_language(self):
        self.assertEqual(set(NEGATIVE_EDITS), set(s.SUPPORTED))
        for code, (_,marker,_,_) in NEGATIVE_EDITS.items():
            with self.subTest(lang=code):
                text, other = self.lines(code)
                lo, hi = s._hybrid_negative_edit(text, other, code)
                self.assertEqual(text[lo:hi], marker)
                for full in (text, other+' 20', other+' now', other.replace(' ', '!',1)+'?'):
                    self.assertIsNone(s._hybrid_negative_edit(text, full, code))
                self.assertIsNone(s._hybrid_negative_edit(other, text, code))
        for text,other,code in [('Please do not not pay.', 'Please do not pay.', 'en'),
                                ('Bitte nicht bezahlen.', 'Bitte bezahlen.', 'it'),
                                ('We noted it.', 'We ed it.', 'en'),
                                ('He is not a guest.', 'He is a guest.', 'xx'),
                                ('Please do not pay 3.50.', 'Please pay 350.', 'en')]:
            self.assertIsNone(s._hybrid_negative_edit(text, other, code))

    def test_missing_extension_cannot_activate_the_veto(self):
        text, full = self.lines('en')
        with patch.object(s, '_audio_rs', SimpleNamespace(hybrid_gap=Mock())):
            self.assertIsNone(s._hybrid_gap((text,'en',.99), (full,'en',.99),
                                           [([],text)], [([],full)], 2*s.SR))
            s._audio_rs.hybrid_gap.assert_not_called()


class OverlapEnding(unittest.TestCase):
    prefix = '先日のご依頼について担当の者からご連絡をいたします。'
    full = '先日のご依頼については担当の者からご連絡をいたします。'
    suffix = 'します'

    def setUp(self):
        for item in (patch.multiple(s.sess, mic_profile='dual_omni', cust_lang='en', staff_lang='ja'),
                     patch.object(s, 'asr_on_card', return_value=True),
                     patch.object(s, 'overloaded', return_value=False), patch.object(s, 'dlg_log')):
            item.start()
            self.addCleanup(item.stop)
        self.ch = SimpleNamespace(utt_id='one', shared=True, resolved='staff', rec_lang='ja',
                                  rec_blocks=119, last_prob=.99, _preview_tried='one',
                                  _sp_snap=dict(nb=140, pending_cut=None), _buf_v=bytearray([1]*119+[0]*21))

    def evidence(self, base, target):
        def packet(rows):
            return [([SimpleNamespace(text=w, t0_ms=x, t1_ms=y, p=p) for w,x,y,p in rows], '')]
        short = [(c, x, x+80, .99) for c,x in zip(self.suffix, [240,400,480])]
        whole = [(s._norm_cmp(target)[:-3], 0, 3520, .99)]
        whole.extend((w, x+3520, y+3520, p) for w,x,y,p in short)
        return s._HybridOverlap(base, 960, 288, packet(short), packet(whole))

    def compare(self, *, prefix=None, end=None, full=None, trust=.99, proof=True, rescue=False):
        base = self.prefix if prefix is None else prefix
        source = s._merge_chunk(base, self.suffix if end is None else end)
        ch = self.ch
        ch._extra_reads = 0
        ch._asr_pin = Mock(return_value=(self.full if full is None else full, 'ja', trust))
        result = s.Channel._context_end(ch, np.zeros(140*512, 'f'), source, 'ja', .99,
                                        whole=True, rescue=rescue,
                                        overlap=(self.evidence(base, full or self.full) if proof else None))
        ch._asr_pin.assert_called_once()
        return result

    @unittest.skipIf(core is None, 'Python reference path')
    def test_whole_sentence_recovers_middle_without_duplicated_overlap(self):
        self.assertIsNone(self.compare(proof=False))
        self.assertEqual(self.compare(), (self.full, 'ja', .99))

    def test_keep_unmatched_ending_or_a_repeat_already_in_committed_speech(self):
        self.assertIsNone(self.compare(end='新しい'))
        self.assertIsNone(self.compare(prefix=self.prefix+self.suffix))
        self.assertIsNone(self.compare(end='しました'))
        self.assertIsNone(self.compare(trust=.91))
        self.assertIsNone(self.compare(full=self.full[:-1]))
        self.assertIsNone(self.compare(end='します', rescue=True))

    def test_correction_cannot_change_a_number_a_deadline_or_a_negative(self):
        for extra, changed in [('15', '16'), ('明日', '今日'), ('できません', 'できます')]:
            with self.subTest(extra=extra):
                a = self.prefix.replace('担当', extra+'担当')
                b = self.full.replace('担当', changed+'担当')
                self.assertIsNone(self.compare(prefix=a, full=b))


    @unittest.skipIf(core is None, 'Python reference path')
    def test_finalizer_after_cancelled_stream_uses_only_two_scheduled_reads(self):
        class BeforeDisplay(Exception):
            pass

        proof = self.evidence(self.prefix, self.full)
        def read(signal, language):
            self.assertEqual(language, 'ja')
            short = signal.size < s.SR
            tokens = (proof.short if short else proof.whole)[0][0]
            ne._capture_tokens(SimpleNamespace(tokens=tokens))
            return self.suffix if short else self.full, language, .99

        pcm = np.arange(140*512,dtype='f') / 1.e6
        ch = s.Channel.__new__(s.Channel)
        ch.__dict__.update(vars(self.ch))
        ch._buf_v[:119] = bytes([1]*119)
        ch.__dict__.update(_hybrid=None,buf=list(pcm.reshape(-1,512)),buf_n=pcm.size,voiced_n=119,
            role='shared', shared=True, vis=True, vis_dead=False, last_lang='ja', aux=True,
            rec_text=self.prefix, _claim=Mock(), _sp_snapshot=Mock(return_value=ch._sp_snap),
            _window=lambda:pcm,_own=True,diar=None,diar_ov=0., stop_evt=Event(),
            _quiet_level=Mock(return_value=None), _is_quiet=Mock(return_value=False),
            _forced_lang=lambda:'ja', _asr_pin=Mock(side_effect=read),
            _resolve_role=lambda lang:'staff', _pair_role=lambda:None)
        model = ne.NemotronASR.__new__(ne.NemotronASR)
        model.hybrid_enabled = True
        strip = s.strip_bubble_foreign
        def display(*args):
            if ch._asr_pin.call_count == 2:
                raise BeforeDisplay
            return strip(*args)
        with patch.object(s,'asr',model), patch.object(s.hub,'broadcast'), \
             patch.object(s.Channel,'_whole_input',lambda c,x,count:x.copy()), \
             patch.object(s, 'ASR_CHUNK_OVERLAP_S', .3), patch.object(s,'_hybrid_gap') as gap, \
             patch.object(s,'strip_bubble_foreign',side_effect=display) as show:
            with self.assertRaises(BeforeDisplay):
                ch.do_final()
        gap.assert_not_called()
        self.assertEqual([a.args[0].size//512 for a in ch._asr_pin.call_args_list], [30,140])
        self.assertEqual(show.call_args.args[0], self.full)

    def test_duplicate_proof_disabled_without_a_matching_native_core(self):
        with patch.object(s, '_audio_rs', None):
            self.assertIsNone(self.compare())

    def test_turn_timestamps_and_role_are_required(self):
        ch = self.ch
        ch.brk_src = 'pause'
        ch._sp_snap['pending_cut'] = 60
        with patch.object(s, 'asr', SimpleNamespace(hybrid_enabled=True)), \
                patch.object(s, '_audio_rs', SimpleNamespace(hybrid_overlap=Mock())):
            def ready():
                return s._hybrid_overlap_ready(ch, 140, 110, 119)
            self.assertTrue(ready())
            for fact, wrong in dict(_preview_tried='old', resolved='client', rec_lang='en',
                                    _turn_gen=3, _cpu_restored=2, _skip_spans=[(3, 18)],
                                    _diar_ambiguous_at=55, brk_src='diar',
                                    _sp_snap={'nb':140, 'pending_cut':117},
                                    _buf_v=bytearray(140), _src_gen=9).items():
                with self.subTest(fact=fact), patch.object(ch, fact, wrong, create=True):
                    self.assertFalse(ready())
            ch._buf_v[127] = 1
            self.assertFalse(ready())

    @unittest.skipIf(core is None, 'Python reference path')
    def test_native_overlap_requires_a_single_timed_copy_at_both_endpoints(self):
        proof = self.evidence(self.prefix, self.full)
        a, b = s._hybrid_packet(proof.short), s._hybrid_packet(proof.whole)
        def match(tail=a, whole=b, text=self.full):
            return core.hybrid_overlap(self.suffix, text, 4480, 960, 288, tail, whole)
        self.assertTrue(match())
        # A tolerant start never permits a consistently late second copy.
        for dt in (0, 80, 81, 155, 160, 161):
            with self.subTest(shift=dt):
                shifted = [(w,x+dt,y+dt,p) for w,x,y,p in b[1:]]
                self.assertEqual(match(whole=b[:1]+shifted), dt <= 80)
        self.assertFalse(match(tail=[]))
        self.assertFalse(match(whole=b[:-1]))
        self.assertFalse(match(tail=[(self.suffix,240,560,.99)]))
        self.assertFalse(match(tail=[(w,x+80,y+80,p) for w,x,y,p in a]))
        self.assertFalse(match(tail=[(w,x,y,.74) for w,x,y,p in a]))
        self.assertFalse(match(whole=[(w,x-240,y-240,p) if i else (w,0,3100,p)
                                     for i,(w,x,y,p) in enumerate(b)]))
        self.assertFalse(match(text=self.full+self.suffix, whole=b+[b[-1]]))
        self.assertFalse(match(whole=b[:1]+[b[2],b[1],b[3]]))
        self.assertFalse(match(whole=b[:-1]+[(self.suffix[-1],4000,4080,float('nan'))]))
        self.ch.diar_ov = s.DIAR_OVER_SHARE
        self.assertIsNone(self.compare())


    @unittest.skipIf(core is None, 'Python reference path')
    def test_overlap_with_jitter_and_shifted_negative_controls(self):
        rng = random.Random(4208)
        for _ in range(1000):
            count = rng.randrange(3,7)
            end = rng.choice(['abcdef','галере','あぬのがいお','语言回应现在',
                              '한글안녕하세','éíôöôî','عملاءع'])[:count]
            ms, tail = rng.randrange(75,670)*32, rng.randrange(26,37)*32
            delta = ms - tail
            head = 'international'
            a = [(c, j*64+144, j*64+224, .98) for j,c in enumerate(end)]
            jitter = rng.randint(-70,70)
            b = [(head,0,delta-20,.99)] + [(c,delta+x+jitter,delta+y+jitter,p) for c,x,y,p in a]

            def proof(short=a, whole=b, text=head+end):
                return core.hybrid_overlap(end, text, ms, tail, 288, short, whole)

            self.assertTrue(proof())
            self.assertFalse(proof(short=[(c,x+210,y+210,p) for c,x,y,p in a]))
            self.assertFalse(proof(whole=b[:1]+[(c,x+225,y+225,p) for c,x,y,p in b[1:]]))
            self.assertFalse(proof(text=head+end+'Z'))
            self.assertFalse(proof(whole=b+b[-1:]))
            self.assertFalse(proof(short=a[:1]+a[2:]))
            self.assertFalse(proof(short=a[:-1]+[(a[-1][0],a[-1][1],a[-1][2],.69)]))
            self.assertFalse(proof(whole=[(head+end,0,delta-20,.99)]+b[1:], text=head+end+end))
            self.assertFalse(proof(short=[(end,144,384,.99)]))


class Alignment(unittest.TestCase):
    def test_prefix_keeps_long_text_semantics(self):
        for a,b in [('', ''), ('yes','yes'), ('一'*199,'二'+'一'*198),
                    ('一'*200,'二'+'一'*199),('映画は明日','映画は明後日')]:
            self.assertEqual(s._hybrid_prefix_score(a,b), s._text_sim(a,b))

    def test_fallback_and_ratio(self):
        def fail(*args):
            raise RuntimeError("optional backend unavailable")

        for rs in (None,SimpleNamespace(),core,SimpleNamespace(hybrid_matches=fail)):
            with self.subTest(available=rs is not None),patch.object(s,'_audio_rs',rs):
                for x,y in [('', ''), ('abcdefgh', 'xbyzcdefghi'), ('あい本', '本あい'),
                            ('напомни', 'напомню'), ('a'*1025, 'barcode')]:
                    ref = difflib.SequenceMatcher(None,x,y,autojunk=False)
                    anchors, ratio = s._hybrid_alignment(x,y)
                    self.assertEqual(anchors,[b for b in ref.get_matching_blocks() if b.size >= 3])
                    self.assertEqual(ratio,ref.ratio())


class Pending(unittest.TestCase):
    def setUp(self):
        engine = SimpleNamespace(device='cuda',_preview_session=object())
        self.ch = ch = SimpleNamespace(utt_id='t',rec_lang='en',rec_blocks=40,
                    rec_text='I am looking for the station near the park',
                    buf=[object() for _ in range(60)],_turn_blk_src='a',vis=True,vis_dead=False,
                    stop_evt=Event(),_pin_agrees=Mock(return_value=True),_third_watch=Mock(return_value=False))
        self.turn = turn = ch._hybrid = s._HybridTurn(ch,engine,0)
        turn.pending = Future()
        turn.result = ('I am looking for the station',.98,'I am looking for')
        for item in (patch.object(s,'asr',engine),patch.object(s,'text_lang_proof',return_value=True),
                     patch.object(s,'text_garbage',return_value=False),patch.object(s,'dlg_log')):
            item.start()
            self.addCleanup(item.stop)

    def test_completed_revision_wins_over_an_obsolete_short_one(self):
        ch, t = self.ch, self.turn
        t.result = ('I am nowhere near the office', .99, '')
        new = (ch.rec_text + ' this morning', .98, '')
        t.pending.set_result((new, .025))
        self.assertTrue(s.Channel._preview_partial(ch, t, None, False, False))
        self.assertEqual(t.result, new)
        self.assertIsNone(t.pending)
        ch._third_watch.assert_called_once_with('en', .98, new[0])
        self.assertTrue(t._take_pending())
        self.assertEqual(t.cost, .025)
        self.assertEqual((ch.rec_blocks, t.cursor), (40, 0))

    def test_blank_revision_does_not_publish_or_end_early(self):
        ch, t = self.ch, self.turn
        t.seconds = 3.2
        t.result = ('', 0., '')
        t.pending.set_result((t.result, .03))
        with patch.object(s.hub, 'broadcast') as send:
            self.assertTrue(s.Channel._preview_partial(ch, t, None, True, True))
            self.assertIsNone(t.pending)
            self.assertFalse(s.Channel._preview_partial(ch, t, None, True, True))
            send.assert_not_called()
        ch._pin_agrees.assert_not_called()

    def test_old_good_text_cannot_mask_bad_new_revision(self):
        ch, t = self.ch, self.turn
        t.result = (ch.rec_text, .99, '')
        with patch.object(s.hub, 'broadcast') as send:
            for cause in ('failed', 'cancelled', 'empty', 'prefix', 'slow', 'source', 'pause', 'role', 'language'):
                with self.subTest(cause=cause):
                    t.pending = Future()
                    t.result = (ch.rec_text, .99, '')
                    ch._turn_blk_src = 'b' if cause == 'source' else 'a'
                    ch._own = cause != 'role'
                    ch.brk_i = 50 if cause == 'pause' else None
                    ch._pin_agrees.return_value = cause != 'language'
                    t.seconds, t.cost = 3., 0.
                    if cause == 'failed':
                        t.pending.set_exception(ValueError('decode'))
                    elif cause == 'cancelled':
                        t.pending.cancel()
                    else:
                        update = None if cause == 'empty' else (
                            'A completely different sentence' if cause == 'prefix' else ch.rec_text, .99, '')
                        t.pending.set_result((update, 2.6 if cause == 'slow' else .01))
                    self.assertFalse(s.Channel._preview_partial(ch, t, None, True, True))
                    if cause == 'slow':
                        self.assertGreater(t.engine.preview_cooldown, 0.)
            send.assert_not_called()
        ch._third_watch.assert_not_called()

    def test_busy_worker_cannot_stall_audio_or_justify_an_unreliable_prefix(self):
        ch, t = self.ch, self.turn
        t.pending.result = Mock(side_effect=AssertionError("waited on unfinished work"))
        with patch.object(s.hub, 'broadcast') as send:
            self.assertIsNone(s.Channel._preview_partial(ch, t, None, True, True))
            self.assertTrue(t.advance(ch))
            self.assertIs(s.Channel._preview_partial(ch, t, None, True, True), False)
            self.assertIsNone(t.candidate(ch, None, final=True))
            self.assertEqual((ch.rec_blocks, t.cursor), (40, 0))
            t.result = (ch.rec_text + ' today', .98, '')
            self.assertTrue(s.Channel._preview_partial(ch, t, None, False, False))
            t.pending.result.assert_not_called()
            send.assert_not_called()
        ch._third_watch.assert_called_once()


    def test_in_flight_revision_can_win_once_only_after_normal_checks(self):
        ch, t = self.ch, self.turn
        self.assertIsNone(s.Channel._preview_partial(ch,t,None,False,False))
        t.pending.set_result(((ch.rec_text+' today',.99,''),.02))
        self.assertTrue(s.Channel._preview_partial(ch,t,None,False,False))
        self.assertEqual(ch._pin_agrees.call_count,2)
        ch._third_watch.assert_called_once()

    def test_no_retry_after_source_change_or_failed_language_check(self):
        ch,t=self.ch,self.turn
        for reason in ('stop','pin','cut','source','low','different','no_worker'):
            with self.subTest(reason=reason):
                ch.stop_evt=Event()
                if reason=='stop':
                    ch.stop_evt.set()
                ch._pin_agrees.return_value=reason!='pin'
                ch.brk_i=20 if reason=='cut' else None
                ch._turn_blk_src='b' if reason=='source' else 'a'
                t.result = ('Other conversation' if reason=='different' else 'I am looking for',
                            .81 if reason=='low' else .98,'')
                if reason=='no_worker':
                    t.pending=None
                self.assertIs(s.Channel._preview_partial(ch,t,None,True,True),False)
                self.assertFalse(t.rechecked)


class PauseEvidence(unittest.TestCase):
    @staticmethod
    def pair(values, *, shift=0., swap=False, flag=None, state=None):
        ac = acengine.PairEngine()
        ac.set_profile('dual_omni')
        ac.sync_code = Mock(return_value=state)
        for i,delta in enumerate(values):
            level = (-delta if swap else delta) + shift
            row = [0]*32
            row[acengine.TMID] = 100+i*.5
            row[acengine.D] = level
            row[acengine.DONE] = True
            row[acengine.FRA] = row[acengine.FRB] = 15
            row[acengine.VOA] = row[acengine.VOB] = 12
            row[acengine.LEVA],row[acengine.LEVB] = -35.+level, -35.
            if flag is not None and i==2:
                row[flag] = True
            ac._w.append(tuple(row))
        return ac

    def test_level_contrast_is_relative_not_an_identity_or_clock_lag(self):
        x = [-12.,-13.,-16.,-18.,0.,2.,-2.,-4.,-6.]
        for shift,swap,state in itertools.product((-9.,0.,12.), (True,False),
                                                    (None,'unsync','not-calibrated')):
            ac=self.pair(x,shift=shift,swap=swap,state=state)
            self.assertTrue(ac.pause_contrast(100.,102.,104.))
            self.assertFalse(ac._centers())
            self.assertFalse(ac.pause_contrast(100.,100.5,104.))

    def test_no_spatial_support_from_drift_peak_bad_capture_or_clipping(self):
        for series in ([1.]*9, [2.*n for n in range(9)], [0.]*5+[15.]+[0.]*3,
                       [2.]*4+[0.]+[4.]*4, [1.]*3+[float('nan')]+[12.]*5):
            self.assertFalse(self.pair(series).pause_contrast(100.,102.,104.))
        values=[-10.]*4+[0.]+[6.]*4
        for flag in (acengine.GAPA,acengine.LOSSB,acengine.CLIPB):
            self.assertFalse(self.pair(values,flag=flag).pause_contrast(100.,102.,104.))
        self.assertFalse(self.pair(values,state='capture-gap').pause_contrast(100.,102.,104.))
        ac = self.pair(values)
        ac._processing = Mock(return_value={'a':{'penalty_db':2.}})
        self.assertFalse(ac.pause_contrast(100.,102.,104.))


class OpeningHandoff(unittest.TestCase):
    def setUp(self):
        engine = SimpleNamespace(device='cuda',_preview_session=object())
        for item in (patch.multiple(s.sess, mic_profile='dual_omni', lang_mode='auto',
                                    cust_lang=None, staff_lang='ja'),
                     patch.object(s, 'asr', engine), patch.object(s, 'asr_on_card', return_value=True),
                     patch.object(s, 'overloaded', return_value=False), patch.object(s,'dlg_log'),
                     patch.object(s.Channel,'_asr_input',side_effect=lambda ch, pcm, hi: pcm)):
            item.start()
            self.addCleanup(item.stop)
        ac = s.PairEngine.__new__(s.PairEngine)
        timestamps = [100.+i*.032 for i in range(240)]
        ac.level_transition = Mock(return_value=timestamps[149])
        prefix = 'I would like to change the delivery'
        self.full = prefix + ' address'
        self.ch = ch = SimpleNamespace(utt_id='t',rec_lang='en',rec_blocks=70,
            rec_text=prefix,live_text=prefix,shared=True,resolved='client',ac=ac,
            buf=[np.full(512,i,'f') for i in range(240)],_buf_t=timestamps,
            vis=True,vis_dead=False,stop_evt=Event(),last_prob=.99,
            _det_lang=Mock(side_effect=['en','ja']),_sentence_break=Mock(return_value=True),
            _asr_pin=Mock(return_value=(self.full,'en',.99)))
        self.turn = t = ch._hybrid = s._HybridTurn(ch,engine,0)
        t.cursor = len(ch.buf)
        t.result = (self.full+'.',.99,self.full)

    def split(self):
        return s.Channel._hybrid_opening_break(self.ch,self.turn,0,len(self.ch.buf))

    def read(self):
        return s.Channel._hybrid_edge_read(self.ch,self.turn,s._turn_pcm(self.ch.buf,0,150),150)

    def test_verified_context_does_not_move_the_cut_or_copy_audio_into_next_turn(self):
        ch,t = self.ch,self.turn
        original = tuple(ch.buf)
        def split(cut,hard):
            self.assertEqual((cut,hard),(150,True))
            self.assertEqual(self.read(),(self.full,'en',.99))
            np.testing.assert_array_equal(ch._asr_pin.call_args[0][0],np.concatenate(original[:160]))
            self.assertIsNone(self.read())  # the shared repair budget is exhausted
            ch._asr_pin.assert_called_once()
            return True
        ch._sentence_break.side_effect=split
        self.assertTrue(self.split())
        self.assertIsNone(t.handoff)
        self.assertEqual(ch.rec_lang,'ja')
        self.assertEqual(tuple(ch.buf),original)
        left,right = [c[0][0] for c in ch._det_lang.call_args_list]
        self.assertLess(left.max(),right.min())

    def handoff(self,cut=160,hard=True):
        ch = self.ch
        ch._own = False  # the new voice is known, the old audio still needs a final
        ch._forced_lang = lambda: ch.rec_lang
        ch.hidden = False
        ch._cut_pause = lambda lo: lo
        self.assertTrue(s.Channel._speaker_change(ch,cut,'ja','detected',hard=hard))
        self.assertEqual(ch.rec_lang,'ja')
        ch.rec_lang='en'
        args,kw = ch._sentence_break.call_args
        self.assertEqual((args,kw['tail'],kw['hard']),((cut,),'',hard))
        return kw['text']

    def test_hard_change_reads_uncommitted_audio_without_inserting_a_mixed_draft(self):
        # None makes _sentence_break run the ordinary bounded tail on [:cut].
        self.assertIsNone(self.handoff())
        self.assertEqual(self.ch.rec_blocks,70)
        self.ch._asr_pin.assert_not_called()

    def test_hard_change_preserves_current_text_on_small_gap_or_untrusted_context(self):
        ch,t = self.ch,self.turn
        ch._skip_spans=[]
        self.assertEqual(self.handoff(140),ch.live_text)
        self.assertEqual(self.handoff(hard=False),ch.live_text)
        for obj,key,val in ((t,'cursor',150),(t,'lo',1),(t,'background',False),(t,'pause',(160,'client')),
                            (ch,'_skip_spans',[(50,70)]),(ch,'resolved','staff'),
                            (s.sess,'mic_profile','dual_cardioid'),(s.sess,'cust_lang','en'),
                            (s.sess,'lang_rev',s.sess.lang_rev+1)):
            with self.subTest(key=key),patch.object(obj,key,val):
                self.assertEqual(self.handoff(),ch.live_text)
        with patch.object(s,'overloaded',return_value=True):
            self.assertEqual(self.handoff(),ch.live_text)
        ch.stop_evt.set()
        self.assertEqual(self.handoff(),ch.live_text)

    def narrow(self, votes=('ja',), *, same=True):
        ch = self.ch
        ch._det_lang = Mock(side_effect=votes)
        raw=s._turn_pcm(ch.buf,70,len(ch.buf))
        peer=raw if same else -raw
        return s.Channel._hybrid_recovery_head(ch,70,len(ch.buf),raw,peer,'en','ja')

    def test_rollback_mixed_window_advances_only_the_verified_head(self):
        ch = self.ch
        ch._hybrid=None
        ch._preview_tried=ch.utt_id
        ch._own=True
        ch.brk_src,ch.brk_i='pause',160
        cap,selected,hi=self.narrow()
        self.assertIs(cap,selected)
        self.assertEqual(hi,70+int(s.DET_HEAD_S*s.SR/512))
        self.assertLess(hi,ch.brk_i)
        np.testing.assert_array_equal(cap,s._turn_pcm(ch.buf,70,hi))
        self.assertEqual(ch.rec_blocks,70)
        self.assertEqual(ch.rec_lang,'en')
        ch._sentence_break.assert_not_called()
        self.assertEqual(ch._det_lang.call_count,1)

    def test_rollback_rechecks_a_different_input_and_rejects_no_proof(self):
        ch = self.ch
        ch._hybrid=None
        ch._preview_tried=ch.utt_id
        ch._own=True
        ch.brk_src,ch.brk_i='pause',160
        self.assertIsNone(self.narrow((None,)))
        self.assertIsNone(self.narrow(('ja',None),same=False))
        self.assertIsNotNone(self.narrow(('ja','en'),same=False))
        for obj,key,val in ((ch,'_hybrid',self.turn),(ch,'brk_src','src'),(ch,'brk_i',72),
                            (ch,'_preview_tried','old'),(ch,'resolved','staff'),(ch,'_own',False),
                            (s.sess,'cust_lang','en'),(s.sess,'mic_profile','single')):
            with self.subTest(key=key),patch.object(obj,key,val):
                self.assertIsNone(self.narrow())
                ch._det_lang.assert_not_called()
        ch._buf_t[150]=None
        self.assertIsNone(self.narrow())
        ch._det_lang.assert_not_called()

    def test_live_rollback_rechecks_buffer_only_after_a_verified_partial(self):
        class Published(Exception):
            pass

        class ChannelProbe(SimpleNamespace):
            def __setattr__(self,name,value):
                super().__setattr__(name,value)
                if name=='live_text':
                    raise Published  # stop just before display and translation

        s.asr.lock=SimpleNamespace(locked=lambda:False)
        for vote in ('ja',None):
            with self.subTest(tail=vote):
                ch=ChannelProbe(**vars(self.ch))
                ch.__dict__.update(q=None, role='shared', buf_n=len(ch.buf)*512, _hybrid=None,
                    _preview_tried=ch.utt_id, _own=True, brk_src='pause', brk_i=160,
                    _shared_cands=lambda:None, _chunk_bounds=lambda:(70,len(ch.buf)),
                    _det_lang=Mock(side_effect=['ja','en',vote]), _pace=Mock(),
                    _forced_lang=lambda:'en', _asr_pin=Mock(return_value=('address please','en',.99)),
                    _chunk_time=lambda i:i*.032, _is_quiet=lambda pcm:False)
                with patch.object(s.Channel,'_pair_language_break',return_value=False), \
                     patch.object(s.Channel,'_cardioid_handoff',return_value=False), \
                     self.assertRaises(Published):
                    s.Channel.do_partial(ch,0.)
                expected=70+int(s.DET_HEAD_S*s.SR/512) if vote else len(ch.buf)
                self.assertEqual((ch.rec_blocks,ch._aud_blocks),(expected,expected))
                self.assertEqual(ch.last_partial==0.,bool(vote))
                ch._asr_pin.assert_called_once()
                np.testing.assert_array_equal(ch._asr_pin.call_args.args[0],s._turn_pcm(ch.buf,70,expected))
                self.assertEqual(ch.rec_lang,'en')

    def blank_edge(self):
        ch=self.ch
        ch.rec_lang='ja'
        ch.resolved=None
        ch._hybrid=None
        ch._aux_owned=ch.hidden=ch._diar_gap=False
        ch._turn_gen=ch._src_gen=4
        ch._own=True
        ch._skip_spans=[(10,70)]
        ch._stuck_win=(70,190)
        ch._buf_v=bytearray([1]*125+[0]*13+[1]*102)
        ch.ac.pause_contrast=Mock(return_value=True)
        ch._owner_live=Mock(return_value=True)
        ch._hybrid_silent_edge=(s.Channel._hybrid_mark(ch),70,138)
        ch.brk_i=None
        ch._det_lang=Mock(side_effect=['ja','en'])
        return ch

    def test_two_growing_blanks_with_a_pause_preserve_the_unread_audio(self):
        with patch.object(s.sess,'cust_lang','en'),patch.object(s.asr,'hybrid_enabled',True,create=True):
            ch=self.blank_edge()
            data=tuple(ch.buf)
            self.assertFalse(s.Channel._hybrid_pause_break(ch,70,190,'ja','en'))
            self.assertIsNotNone(ch._hybrid_silent_edge)
            self.assertTrue(s.Channel._hybrid_pause_break(ch,70,240,'ja','en'))
            ch._sentence_break.assert_called_once_with(138,hard=True)
            self.assertIsNone(ch._hybrid_silent_edge)
            self.assertEqual(ch.rec_lang,'en')
            self.assertIsNone(ch.resolved)
            self.assertEqual(data,tuple(ch.buf))
            self.assertEqual(ch.rec_blocks,70)
            self.assertEqual([item.args[1] for item in ch._det_lang.call_args_list],[None,None])
            self.assertTrue(np.all(ch._det_lang.call_args_list[0].args[0]<138))
            self.assertTrue(np.all(ch._det_lang.call_args_list[1].args[0]>=138))
            ch._asr_pin.assert_not_called()

    def test_a_real_pause_alone_cannot_split_a_bilingual_window(self):
        with patch.object(s.sess,'cust_lang','en'),patch.object(s.asr,'hybrid_enabled',True,create=True):
            ch=self.blank_edge()
            ch.ac.pause_contrast.return_value=False
            self.assertFalse(s.Channel._hybrid_pause_break(ch,70,240,'ja','en'))
            ch._det_lang.assert_not_called()
            ch._sentence_break.assert_not_called()
            for owner in ([False], [True,False]):
                ch=self.blank_edge()
                ch.ac.pause_contrast.return_value=True
                ch._owner_live.side_effect=owner
                self.assertFalse(s.Channel._hybrid_pause_break(ch,70,240,'ja','en'))
                ch._sentence_break.assert_not_called()

    def test_no_split_on_a_single_blank_stale_audio_or_unrelated_voice(self):
        with patch.object(s.sess,'cust_lang','en'),patch.object(s.asr,'hybrid_enabled',True,create=True):
            for key,value in (('_stuck_win',(70,138)),('_stuck_win',(71,190)),
                              ('_turn_blk_src','b'),('_src_gen',5),('hidden',True),
                              ('_aux_owned',True),('_diar_gap',True),('resolved','client'),
                              ('_skip_spans',[(100,160)]),('_buf_v',bytearray(240))):
                ch=self.blank_edge()
                setattr(ch,key,value)
                with self.subTest(key=key):
                    self.assertFalse(s.Channel._hybrid_pause_break(ch,70,240,'ja','en'))
                    ch._sentence_break.assert_not_called()
                    self.assertEqual(ch.rec_lang,'ja')

    def test_stalled_window_needs_two_disjoint_language_checks_and_a_live_session(self):
        with patch.object(s.sess,'cust_lang','en'),patch.object(s.asr,'hybrid_enabled',True,create=True):
            for votes in (['en'],[None],['ja',None],['ja','ja'],['ja','fr']):
                ch=self.blank_edge()
                ch._det_lang.side_effect=votes
                self.assertFalse(s.Channel._hybrid_pause_break(ch,70,240,'ja','en'))
                ch._sentence_break.assert_not_called()
                self.assertIsNone(ch._hybrid_silent_edge)
            ch=self.blank_edge()
            ch._sentence_break.return_value=False
            self.assertFalse(s.Channel._hybrid_pause_break(ch,70,240,'ja','en'))
            self.assertEqual(ch.rec_lang,'ja')
            ch=self.blank_edge()
            ch._buf_t[111]=None
            self.assertFalse(s.Channel._hybrid_pause_break(ch,70,240,'ja','en'))
            ch._det_lang.assert_not_called()

    def resume_fixture(self):
        ch=self.ch
        ch._own=True
        ch.brk_src='pause'
        ch.brk_i=len(ch.buf)-1
        ch._cadence=Mock(return_value=max(s.PARTIAL_EVERY,s.GPU_PARTIAL_EVERY))
        ch._diar_gap=ch._aux_owned=ch.hidden=False
        ch.last_partial=100.
        ch.ac.level_transition.return_value=ch._buf_t[115]
        return ch

    def test_cancelled_preview_only_marks_the_existing_check_due(self):
        ch=self.resume_fixture()
        engine=self.turn.engine
        engine.cancel_preview=Mock()
        data=tuple(ch.buf)
        with patch.object(s,'NemotronASR',type(engine)):
            s.Channel._feed_preview(ch)
            self.assertIsNone(ch._hybrid)
            engine.cancel_preview.assert_called_once_with(self.turn)
            self.assertEqual((ch.last_partial,ch.rec_blocks,ch.rec_lang),(0.,70,'en'))
            ch.last_partial=100.
            s.Channel._feed_preview(ch)
            self.assertEqual(ch.last_partial,100.)
        ch._sentence_break.assert_not_called()
        ch._asr_pin.assert_not_called()
        ch._det_lang.assert_not_called()
        self.assertEqual(data,tuple(ch.buf))

    def test_pause_check_requires_a_continuous_unread_step_and_capacity(self):
        ch=self.resume_fixture()
        def ready():
            return s.Channel._hybrid_resume_check(ch,self.turn)
        self.assertTrue(ready())
        for point in (None,ch._buf_t[69],ch._buf_t[-60]):
            ch.ac.level_transition.return_value=point
            self.assertFalse(ready())
        ch.ac.level_transition.return_value=ch._buf_t[115]
        times=ch._buf_t.copy()
        times[104]=None
        for obj,key,value in ((ch,'_buf_t',times),(ch,'brk_src','diar'),(ch,'brk_i',120),
                              (ch,'_own',False),(ch,'_diar_gap',True),(ch,'_aux_owned',True),
                              (ch,'_cadence',Mock(return_value=ch._cadence()+.5)),
                              (ch,'resolved','staff'),(self.turn,'pause',(90,'client')),
                              (self.turn,'background',False),(self.turn,'lo',40),
                              (s.sess,'mic_profile','dual_cardioid'),(s.sess,'cust_lang','en'),
                              (s.sess,'epoch',s.sess.epoch+1)):
            with self.subTest(key=key),patch.object(obj,key,value):
                self.assertFalse(ready())
        with patch.object(s,'overloaded',return_value=True):
            self.assertFalse(ready())
        ch._turn_blk_src='different'
        self.assertFalse(ready())

    def test_when_standard_pair_probes_fit_keep_the_normal_cadence(self):
        ch=self.resume_fixture()
        # A full left probe already suffices. Advancing here can shorten
        # the incoming speaker's first language window by a whole GPU tick.
        cut=ch.rec_blocks+int(np.ceil(s.DET_HEAD_S*s.SR/512))
        self.assertGreater(ch._buf_t[-1]-ch._buf_t[cut-1],3.)
        ch.ac.level_transition.return_value=ch._buf_t[cut-1]
        self.assertFalse(s.Channel._hybrid_resume_check(ch,self.turn))
        ch.ac.level_transition.return_value=ch._buf_t[cut-2]
        self.assertTrue(s.Channel._hybrid_resume_check(ch,self.turn))
        ch._det_lang.assert_not_called()
        ch._sentence_break.assert_not_called()

    def test_no_speech_after_a_mixed_read_allows_one_early_language_check(self):
        ch=self.ch
        ch._own=True
        ch._hybrid=None
        ch._preview_tried=ch.utt_id
        ch.rec_blocks=187
        ch._stuck_win=(174,240)
        ch._cadence=Mock(return_value=max(s.PARTIAL_EVERY,s.GPU_PARTIAL_EVERY))
        ch.last_partial=100.
        with patch.object(s.sess,'cust_lang','en'):
            ch._hybrid_mixed=s.Channel._hybrid_mark(ch)
            s.Channel._hybrid_blank(ch,174,240,'no_speech')
            delay=ch.last_partial+ch._cadence()-100.
            self.assertGreaterEqual(delay,s.THIRD_TRUST_S-66*512/s.SR)
            self.assertLess(delay,ch._cadence())
            ch.last_partial=100.
            s.Channel._hybrid_blank(ch,174,240,'no_speech')
            self.assertEqual(ch.last_partial,100.)
            self.assertEqual(ch.rec_blocks,187)
            ch._asr_pin.assert_not_called()
            ch._det_lang.assert_not_called()

    def test_no_early_check_for_low_confidence_stale_source_or_slow_device(self):
        ch=self.ch
        ch._own=True
        ch._hybrid=None
        ch._preview_tried=ch.utt_id
        ch.rec_blocks=187
        ch._stuck_win=(174,240)
        ch.last_partial=100.
        ch._turn_blk_src='a'
        base=max(s.PARTIAL_EVERY,s.GPU_PARTIAL_EVERY)
        ch._cadence=Mock(return_value=base)
        with patch.object(s.sess,'cust_lang','en'):
            ch._hybrid_mixed=s.Channel._hybrid_mark(ch)
            s.Channel._hybrid_blank(ch,174,240,'conf_low')
            self.assertEqual(ch.last_partial,100.)
            for obj,key,val in ((ch,'_turn_blk_src','b'),(ch,'_own',False),(ch,'_stuck_win',None),
                                (ch,'_cadence',Mock(return_value=base+1)),(ch,'rec_blocks',197),
                                (ch,'_hybrid',self.turn),(ch,'_preview_tried','other'),
                                (s.sess,'lang_rev',s.sess.lang_rev+1)):
                ch._hybrid_mixed=s.Channel._hybrid_mark(ch)
                with self.subTest(key=key),patch.object(obj,key,val):
                    s.Channel._hybrid_blank(ch,174,240,'no_speech')
                self.assertEqual(ch.last_partial,100.)

    def test_no_cut_from_levels_or_one_language_vote(self):
        ch = self.ch
        for votes in (['ja'],['en',None],['en','en']):
            ch._det_lang.side_effect = votes
            self.assertFalse(self.split())
        ch._buf_t[100] = None
        ch._det_lang.reset_mock()
        self.assertFalse(self.split())
        ch._det_lang.assert_not_called()
        ch._sentence_break.assert_not_called()
        self.assertIsNone(self.turn.handoff)

    def test_failed_split_releases_context_and_preserves_language(self):
        self.ch._sentence_break.return_value=False
        self.assertFalse(self.split())
        self.assertIsNone(self.turn.handoff)
        self.assertEqual(self.ch.rec_lang,'en')

    def test_no_probe_on_short_second_side_pause_or_different_source(self):
        ch,t = self.ch,self.turn
        ch.ac.level_transition.return_value=ch._buf_t[179]
        self.assertFalse(self.split())
        ch.ac.level_transition.return_value=ch._buf_t[149]
        for obj,name,value in ((ch,'resolved','staff'),(t,'pause',3),(t,'lo',30),
                               (s.sess,'cust_lang','en'),(s.sess,'mic_profile','dual_cardioid')):
            with patch.object(obj,name,value):
                self.assertFalse(self.split())
        ch._turn_blk_src='different'
        self.assertFalse(self.split())
        ch._det_lang.assert_not_called()

    def test_ambiguous_script_number_unstable_draft_or_missing_audio_cannot_extend(self):
        ch,t = self.ch,self.turn
        t.handoff = (150,s._turn_pcm(ch.buf,150,160))
        for ending in (' 1350',' hi',' 受け付けます'):
            line=ch.rec_text+ending
            t.result=(line,.99,line)
            self.assertIsNone(self.read())
        for stream,confidence in ((self.full,.82),('different',.99)):
            t.result=(stream,confidence,self.full)
            self.assertIsNone(self.read())
        t.result=(self.full,.99,self.full)
        with patch.object(s.sess,'staff_lang','fr'):
            t.key=t.identity(ch)
            self.assertIsNone(self.read())
        t.key=t.identity(ch)
        ch._diar_gap=True
        self.assertIsNone(self.read())
        ch._diar_gap=False
        t.result=None
        self.assertIsNone(self.read())
        ch._asr_pin.assert_not_called()

    def test_complete_read_may_end_at_an_agreed_word_before_a_longer_draft(self):
        ch,t = self.ch,self.turn
        t.handoff = (150,s._turn_pcm(ch.buf,150,160))
        proof = self.full+' instead'
        t.result = (proof+'.',.99,proof)
        ch._asr_pin.return_value = (self.full+'.','en',.99)
        self.assertEqual(self.read(), (self.full+'.','en',.99))
        ch._asr_pin.assert_called_once()

    def test_never_cut_a_word_or_drop_a_number_date_or_negation_from_the_proof(self):
        ch,t = self.ch,self.turn
        t.handoff = (150,s._turn_pcm(ch.buf,150,160))
        for more in ('es please','-book now',' 2 times',' tomorrow',' never',
                     ' for an entirely different delivery'):
            with self.subTest(more=more):
                proof = self.full+more
                t.result = (proof+'.',.99,proof)
                ch._extra_reads=0
                self.assertIsNone(self.read())

    def test_unconfirmed_extension_or_word_boundary_change_is_not_a_prefix(self):
        ch,t = self.ch,self.turn
        t.handoff = (150,s._turn_pcm(ch.buf,150,160))
        proof = self.full+' instead'
        t.result = (proof+'.',.99,proof)
        for reading in (proof+' please',self.full.replace('address','add ress'),
                        self.full.replace('change','charge')):
            with self.subTest(reading=reading):
                ch._extra_reads=0
                ch._asr_pin.return_value=(reading,'en',.99)
                self.assertIsNone(self.read())

    def test_require_full_agreement_and_live_utterance_after_read(self):
        ch,t=self.ch,self.turn
        t.handoff=(150,s._turn_pcm(ch.buf,150,160))
        for text,lang,score in ((self.full,'ja',.99),(self.full,'en',.92),
                                (ch.rec_text+' service','en',.99)):
            ch._extra_reads=0
            ch._asr_pin.return_value=(text,lang,score)
            self.assertIsNone(self.read())
        def change_source(*args):
            ch._turn_blk_src='different'
            return self.full,'en',.99
        ch._extra_reads=0
        ch._asr_pin.side_effect=change_source
        self.assertIsNone(self.read())
        self.assertEqual(ch._asr_pin.call_count,4)


class FirstReplyInput(unittest.TestCase):
    def setUp(self):
        engine = SimpleNamespace(device='cuda',_preview_session=object())
        for item in (patch.multiple(s.sess, mic_profile='dual_omni',lang_mode='auto',
                                    cust_lang='ru',staff_lang='ja',active=True,dialog_state='open',
                                    staff_confirmed=False,voice={'staff':{'emb':None}}),
                     patch.object(s,'asr',engine),patch.object(s,'asr_on_card',return_value=True),
                     patch.object(s,'overloaded',return_value=False),patch.object(s,'dlg_log')):
            item.start()
            self.addCleanup(item.stop)
        self.full='ご予約の内容を確認してお知らせします。'
        self.ch = ch = SimpleNamespace(utt_id='t',rec_lang='ja',rec_blocks=151,
            rec_text='ご予約の内容を確認して',shared=True,resolved='staff',sent_chain=1,
            buf=[np.full(512,i,'f') for i in range(253)],aux=object(),
            vis=True,vis_dead=False,stop_evt=Event(),last_prob=.99,
            _asr_pin=Mock(return_value=(self.full,'ja',.99)))
        self.turn=s._HybridTurn(ch,engine,0)
        self.turn.cursor=250
        self.peer=-s._turn_pcm(ch.buf)

    def read(self,lang='ja',lo=3):
        return s.Channel._hybrid_staff_read(
            self.ch,self.turn,lo,len(self.ch.buf),self.peer[lo*512:] if lo else self.peer,lang)

    def test_one_complete_read_without_touching_capture_or_voice(self):
        ch=self.ch
        with patch.object(s.Channel,'_asr_input',return_value=self.peer):
            original,peer,reading=self.read()
            self.assertEqual(reading,(self.full,'ja',.99))
            self.assertIsNone(self.read())
        # Only 250 blocks fit a standard read. The last three remain unread.
        np.testing.assert_array_equal(original,s._turn_pcm(ch.buf,0,250))
        np.testing.assert_array_equal(peer,self.peer[:250*512])
        self.assertEqual(len(ch.buf),253)
        ch._asr_pin.assert_called_once_with(peer,'ja')
        self.assertEqual((ch.rec_text,ch.rec_blocks),('ご予約の内容を確認して',151))
        self.assertIsNone(s.sess.voice['staff']['emb'])
        self.assertFalse(s.sess.staff_confirmed)

    def test_budget_never_rewinds_the_committed_cursor(self):
        ch = self.ch
        ch.rec_blocks = 251
        self.turn.key = self.turn.identity(ch)
        with patch.object(s.Channel,'_asr_input',return_value=self.peer):
            self.assertIsNone(self.read())
        ch._asr_pin.assert_not_called()

    def test_short_initial_window_needs_no_second_selection(self):
        ch = self.ch
        ch.buf = ch.buf[:215]
        self.turn.cursor = len(ch.buf)
        self.peer = self.peer[:len(ch.buf)*512]
        with patch.object(s.Channel,'_asr_input',side_effect=AssertionError('duplicate selection')):
            result = self.read(lo=0)
        self.assertIs(result[1],self.peer)
        self.assertEqual(result[2],(self.full,'ja',.99))

    def test_new_source_must_cover_the_entire_window(self):
        shifted=np.roll(self.peer,512)
        with patch.object(s.Channel,'_asr_input',return_value=shifted):
            self.assertIsNone(self.read())
        with patch.object(s.Channel,'_asr_input',side_effect=lambda ch,pcm,hi:pcm):
            self.assertIsNone(self.read())
        self.ch._asr_pin.assert_not_called()

    def test_refuse_ordinary_turn_other_language_or_unstable_audio(self):
        ch=self.ch
        with patch.object(s.Channel,'_asr_input',return_value=self.peer):
            for obj,name,value in ((ch,'sent_chain',0),(ch,'resolved','client'),
                           (s.sess,'staff_confirmed',True),(self.turn,'lo',2),(self.turn,'pause',3)):
                with patch.object(obj,name,value):
                    self.assertIsNone(self.read())
            self.assertIsNone(self.read('ru'))
            self.assertIsNone(self.read(lo=15))
            ch._skip_spans=[(90,120)]
            self.assertIsNone(self.read())
        ch._asr_pin.assert_not_called()

    def test_reject_changed_number_weak_confidence_and_stale_session(self):
        ch=self.ch
        with patch.object(s.Channel,'_asr_input',return_value=self.peer):
            for result in ((ch.rec_text+'500円です。','ja',.99),
                           (self.full,'ru',.99),(self.full,'ja',.91)):
                ch._extra_reads=0
                ch._asr_pin.return_value=result
                self.assertIsNone(self.read())
            def stop(*args):
                ch.stop_evt.set()
                return self.full,'ja',.99
            ch._extra_reads=0
            ch._asr_pin.side_effect=stop
            self.assertIsNone(self.read())
        self.assertEqual(ch._asr_pin.call_count,4)


@unittest.skipIf(core is None, 'Native time evidence required')
class EdgeWitness(unittest.TestCase):
    def setUp(self):
        self.num = 'тринадцать'
        self.long = [('Подберите', 400, 1900, .99), ('монитор', 2150, 2990, .99),
                     ('три', 3200, 3280, .99), ('над', 3280, 3440, .98), ('цать', 3440, 3520, .96),
                     ('дюймов', 3520, 3920, .98), ('в', 4240, 4320, .95), ('подарок', 4320, 4830, .97)]
        self.short = [(t,a-1664,b-1664,p) for t,a,b,p in self.long[1:6]]
        self.stream = 'Подберите монитор тринадцать дюймов в подарок'
        self.proof = 'монитор тринадцать дюймов'
        self.base = 'Подберите монитор тридцать'
        self.stable = self.stream.split(' в подарок')[0]

    def witness(self, **patches):
        args = dict(full=self.stream,stable=self.stable,sample=self.proof,word=self.num,
                    bounds=(12800,3200,1536),whole=self.long,clip=self.short)
        args.update(patches)
        return core.hybrid_witness(*args.values())

    def test_time_and_unique_context_both_required(self):
        self.assertEqual(self.witness(),(3200,3520))
        for delta in (-81,-80,0,80,81,640):
            packet = [(w,a+delta,b+delta,p) for w,a,b,p in self.short]
            with self.subTest(delta=delta):
                self.assertEqual(bool(self.witness(clip=packet)),abs(delta)<=80)
        for patch1 in (
                dict(full='Иная речь'), dict(clip=[]), dict(whole=self.long[1:]),
                dict(clip=[(self.proof,480,2400,.99)]), dict(sample='монитор иной'),
                dict(clip=[(w,a,b,.89 if w=='над' else p) for w,a,b,p in self.short]),
                dict(whole=[(w,a,b,float('nan')) for w,a,b,_ in self.long]),
                dict(bounds=(12800,3200,0)),dict(bounds=(12800,12000,1536)),
                dict(bounds=(23000,3200,1536)),dict(bounds=(12800,0,1536)),
                dict(stable='Подберите монитор тринадцать'),dict(stable=''),dict(stable='лишнее '+self.stable),
                dict(word='другое'),dict(word='монитор'),dict(word='три'),dict(word=''),
                dict(whole=self.long+[(self.num,5800,6000,.99)],full=self.stream+' '+self.num),
                dict(full=self.stream+' '+self.proof,
                     whole=self.long+[(self.proof,6640,7520,.99)])):
            with self.subTest(patch=patch1):
                self.assertIsNone(self.witness(**patch1))

    def test_only_a_partial_spoken_measurement_can_be_rechecked(self):
        def eligible(a=self.base, b=self.stream, stable=self.stable):
            return s._hybrid_spoken_edge(a,b,stable)
        self.assertEqual(eligible(),self.num)
        for a,b in (
                (self.base+' минут',self.stream), (self.base+' штук', self.stream),
                (self.base+' пять',self.stream), (self.base.replace('тридцать','30'),self.stream),
                (self.base.replace('тридцать','пятьдесят'),self.stream),
                (self.base,self.stream.replace('тринадцать','13')),
                (self.base,self.stream.replace('тринадцать','тридцать')),
                (self.base,self.stream.replace('монитор','инструмент')),
                ('Не '+self.base,self.stream), (self.base,'Не '+self.stream),
                (self.base,self.stream+' за десять евро'),(self.base,self.stream+' 3'),
                (self.base,self.stream.replace('монитор','монитор около'))):
            self.assertIsNone(eligible(a,b,b))
        for unit in ('','дней','часов','недель','рублей','евро','долларов','иен','человек'):
            value=self.stream.replace('дюймов',unit)
            self.assertIsNone(eligible(self.base,value,value))
        for value in ('',self.base,'Подберите монитор тринадцать','Не '+self.stable):
            self.assertIsNone(eligible(stable=value))

    def flow(self, *, return_text=None, score=.98, stop=False, stale=False, fail=False,
             swap=False, shifted=False, earlier=False, conflict=True, extra=0,
             different=False, overlap=False, budget=True, second_voice=False, conflict_at_end=False,
             assigned='client', span='self', no_diar=False, unit='дюймов', pending=None):
        class BeforeDisplay(Exception):
            pass
        def record(packet,stable=''):
            ne._capture_tokens(SimpleNamespace(tokens=[
                SimpleNamespace(text=t,t0_ms=a,t1_ms=b,p=p) for t,a,b,p in packet]),stable)

        n=400 if budget else 240
        pcm=np.arange(n*512,dtype='f')/1.e6
        engine=ne.NemotronASR.__new__(ne.NemotronASR)
        engine.cancel_preview=Mock()
        engine.device='gpu'
        ch=s.Channel.__new__(s.Channel)
        def read(audio,pin):
            if fail:
                raise RuntimeError('unavailable')
            if stop:
                ch.stop_evt.set()
            if stale:
                ch.utt_id='new'
            if shifted:
                record([(w,a+160,b+160,p) for w,a,b,p in self.short])
            else:
                record(self.short)
            return self.proof if return_text is None else return_text, 'ja' if swap else pin, score

        def finish(tail, window):
            ch.rec_text=self.base+' '+unit+' для офиса'
            return ch.rec_text,'ru',.96

        rows=np.zeros((n*4,2), dtype='f')
        rows[:,0]=1.
        if overlap:
            rows[312:328,1]=1.
        if second_voice:
            rows[320,1]=1.
        if conflict_at_end:
            rows[-100:,1]=1.
        ch.bus=s.v2core.SpeakerBus(2)
        ch.bus.bind[0]=assigned
        snap={'nb':n,'pending_cut':pending,'spans':[{'b0':12,'b1':n,'attr':span}]}
        ch.__dict__.update(utt_id='probe',buf=list(pcm.reshape(-1,512)),buf_n=pcm.size,voiced_n=n-10,
            rec_blocks=100,role='shared',shared=True,vis=True,vis_dead=False,last_lang='ru',
            aux=True,rec_lang='ru',rec_text=self.base,last_prob=.95,resolved='client',
            _claim=Mock(),_sp_snapshot=Mock(return_value=snap),
            _window=lambda:pcm,_own=True,diar=None if no_diar else object(),
            turn_d0=0,buf_pre=0,drows=[rows],_diar_n=len(rows),
            diar_ov=1. if conflict_at_end else 0.,stop_evt=Event(),_quiet_level=Mock(return_value=None),
            _is_quiet=Mock(return_value=False),_asr_pin=Mock(side_effect=read),_extra_reads=extra,
            _resolve_role=lambda lang:'client',_pair_role=lambda:None,
            _finish_tail=Mock(side_effect=finish),
            _pin_agrees=Mock(return_value=conflict),
            _context_end=Mock(return_value=None), _src_gen=1,_turn_gen=1)
        def advance(channel,final):
            self.assertTrue(final)
            record(self.long,self.base if earlier else self.stable)
            return True
        with patch.object(s,'asr',engine), patch.object(s,'dlg_log'), \
             patch.object(s,'asr_on_card',return_value=True), patch.object(s,'overloaded',return_value=False), \
             patch.multiple(s.sess,staff_lang='ja',cust_lang='ru',mic_profile='dual_omni'), \
             patch.object(s.Channel,'_context_end',ch._context_end), \
             patch.object(s.Channel,'_whole_input',lambda c,x,count:x.copy() if different else x), \
             patch.object(s.hub,'broadcast'), patch.object(s,'strip_bubble_foreign',side_effect=BeforeDisplay) as show:
            t=s._HybridTurn(ch,engine,0)
            t.advance=advance
            t.cursor=n
            t.result=(self.stream,.99,'')
            t.seconds=n*.032
            ch._hybrid=t
            try:
                s.Channel.do_final(ch)
            except BeforeDisplay:
                pass
        engine.cancel_preview.assert_called_once_with(t)
        self.assertIsNone(ch._hybrid)
        return ch,show.call_args.args[0] if show.called else None,pcm

    def test_local_confirmation_preserves_ordinary_ending_and_cursor(self):
        ch,display,pcm=self.flow(conflict_at_end=True)
        self.assertEqual(display,self.stable+' для офиса')
        self.assertEqual(self.flow()[1],display)
        ch._asr_pin.assert_called_once()
        a,pin=ch._asr_pin.call_args.args
        self.assertEqual(pin,'ru')
        np.testing.assert_array_equal(a,pcm[52*512:148*512])
        self.assertEqual(ch._extra_reads,1)
        self.assertEqual(ch.rec_blocks,100)
        self.assertEqual(ch.rec_text,self.base+' дюймов для офиса')
        ch._finish_tail.assert_called_once()
        ch._context_end.assert_called_once()

    def test_conflict_must_be_proved_without_retry(self):
        for options in (dict(return_text='монитор тридцать дюймов'),dict(score=.87),
                        dict(shifted=True),dict(swap=True),dict(stop=True),dict(stale=True),dict(fail=True)):
            with self.subTest(case=options):
                ch,display,_=self.flow(**options)
                ch._asr_pin.assert_called_once()
                self.assertNotIn(self.num,display or '')
                self.assertEqual(ch._extra_reads,1)
        for options in (dict(budget=False),dict(extra=1),dict(earlier=True),dict(conflict=False),
                        dict(different=True),dict(overlap=True),dict(second_voice=True),
                        dict(assigned='staff'),dict(span='peer'),dict(no_diar=True),
                        dict(unit='дней'),dict(pending=180)):
            with self.subTest(case=options):
                ch,display,_=self.flow(**options)
                ch._asr_pin.assert_not_called()
                self.assertNotIn(self.num,display or '')


class GapSources(unittest.TestCase):
    def setUp(self):
        # The 480..1040 ms ASR gap spans diar rows [16,72) after 320 ms
        # pre-roll. Other speakers before and after this exact turn are ignored.
        ch = self.ch = s.Channel.__new__(s.Channel)
        ch.diar = object()
        ch.turn_d0, ch._diar_n, ch.buf_pre = 20, 72, 10
        ch.bus = s.v2core.SpeakerBus(2)
        ch.bus.bind.update({0: 'staff', 1: 'client'})
        ch.resolved = 'staff'
        ch.diar_ov = 0.
        self.rows = np.ones((140, 2), dtype='f')
        self.rows[36:92, 1] = 0.
        ch.drows = [self.rows[:70], self.rows[70:]]

    def test_boundaries_overlap_and_foreign_voice(self):
        ch = self.ch
        def clear():
            return s._hybrid_gap_clear(ch, (480, 1040))

        self.assertTrue(clear())
        self.rows[36:92, 1] = 1.
        self.assertFalse(clear())
        self.rows[36:92, 0] = 0.
        self.assertFalse(clear())
        self.assertEqual(ch.bus.bind, {0:'staff', 1:'client'})
        ch.bus.bind.pop(1)
        self.assertFalse(clear())
        self.rows[36:92] = (1., 0.)
        self.assertTrue(clear())
        self.rows[40, 0] = np.nan
        self.assertFalse(clear())

    def test_unreliable_interval_must_not_change_original_choice(self):
        ch = self.ch
        for attrs in (dict(_diar_gap=True), dict(_diar_n=71), dict(drows=[]),
                      dict(diar_ov=1.), dict(buf_pre=20), dict(resolved='client')):
            with self.subTest(attrs=attrs), patch.multiple(ch,create=True,**attrs):
                self.assertFalse(s._hybrid_gap_clear(ch,(480,1040)))
        ch.diar = None
        self.assertTrue(s._hybrid_gap_clear(ch,(480,1040)))
        ch.diar_ov = s.DIAR_OVER_SHARE
        self.assertFalse(s._hybrid_gap_clear(ch,(480,1040)))


@unittest.skipIf(core is None, "Python reference path")
class Native(unittest.TestCase):
    def test_unicode_and_ties(self):
        def compare(x, y):
            expected = difflib.SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks()[:-1]
            self.assertEqual(core.hybrid_matches(x,y), expected)
        small = [''.join(w) for n in range(6) for w in itertools.product('ab',repeat=n)]
        for x,y in itertools.product(small,repeat=2):
            compare(x,y)
        rng = random.Random(1576)
        chars = 'aaббが字a٣٣K🎤èé\u0301 '
        for _ in range(280):
            x = ''.join(rng.choices(chars,k=rng.randrange(5,230)))
            cut = rng.randrange(len(x))
            y = x[:cut] + ''.join(rng.choices(chars,k=rng.randrange(30))) + x[cut+rng.randrange(10):]
            compare(x,y)
        compare('а'*200+'本'*250, 'а'*203+'本'*245)
        self.assertIsNone(core.hybrid_matches('а'*1025,'x'))
        self.assertIsNone(core.hybrid_matches('', 'a'*5000))

    def setUp(self):
        self.a = [('please',80,320,.99),('collect',480,720,.96),('luggage',800,1040,.98),
                  ('tomorrow',1120,1520,.98)]
        self.b = [self.a[0],self.a[-1]]

    def gap(self,a=None,b=None,stable=None,ms=1800,stream=None,full=None):
        a = self.a if a is None else a
        b = self.b if b is None else b
        stream = stream or ' '.join(t[0] for t in a)
        full = full or ' '.join(t[0] for t in b)
        decision = core.hybrid_gap(stream, full, stream if stable is None else stable, ms, a, b)
        if decision is not None:
            self.assertEqual(decision[2], stream)
            return decision[:2]
        return None

    def test_clear_internal_or_initial_hole(self):
        self.assertEqual(self.gap(), (480,1040))
        self.assertEqual(self.gap(self.a[1:], self.b[1:]), (480,1040))
        a = [('はい、',0,240,.96), ('こちらに',320,560,.97), ('お荷物を',640,880,.98),
             ('お願いします。',960,1120,.97)]
        self.assertEqual(self.gap(a,[a[0],a[-1]]), (320,880))

    def test_server_only_on_trusted_comparable_readings(self):
        text,full = (' '.join(t[0] for t in row) for row in (self.a,self.b))
        def rows(row):
            return [( [SimpleNamespace(text=w,t0_ms=a,t1_ms=b,p=p) for w,a,b,p in row],text)]
        x,y = rows(self.a),rows(self.b)
        st,reg = (text,'en',.96),(full,'en',.98)
        size = 2*s.SR
        self.assertTrue(s._hybrid_gap(st,reg,x,y,size))
        self.assertFalse(s._hybrid_gap(st,reg,x,y,size,SimpleNamespace(diar_ov=1.)))
        self.assertFalse(s._hybrid_gap(st,reg,x,[()],size))
        for stream,number in [((text,'ja',.96),x), ((text,'en',.89),x), (st,x+x),
                              (st,[(None,text)]), (st,[([object()],text)]),(st,None)]:
            self.assertFalse(s._hybrid_gap(stream,reg,number,y,size))
        with patch.object(s,'_audio_rs',SimpleNamespace(hybrid_gap=lambda *args:(480,1040,text))):
            self.assertFalse(s._hybrid_gap(st,(full+' 3','en',.99),x,y,size))
        with patch.object(s,'_hybrid_preserves',return_value=False):
            self.assertFalse(s._hybrid_gap(st,reg,x,y,size))
        with patch.object(s,'_audio_rs',None):
            self.assertFalse(s._hybrid_gap(st,reg,x,y,size))

    def test_one_negative_elsewhere_cannot_hide_a_new_negative(self):
        def branch(words):
            line=' '.join(t[0] for t in words)
            tokens=[SimpleNamespace(text=w,t0_ms=t0,t1_ms=t1,p=p) for w,t0,t1,p in words]
            return (line,'en',.99),[(tokens,line)]
        words=[('There is no fee.',0,320,.99),('Please',480,720,.99),
               ('never',800,1040,.99),('pay tomorrow.',1120,1520,.99)]
        a,x=branch(words)
        b,y=branch([words[0],words[-1]])
        self.assertEqual(self.gap(words,[words[0],words[-1]]),(480,1040))
        self.assertIsNone(s._hybrid_gap(a,b,x,y,2*s.SR))

    def test_only_an_aligned_negative_is_protected(self):
        for code,(head, word, tail, alternate) in NEGATIVE_EDITS.items():
            with self.subTest(lang=code):
                text, full = Polarity.lines(code)
                a = [(head,80,720,.99),(word,800,1120,.99),(tail,1200,1800,.99)]
                b = a[:1]+([(alternate,800,1120,.99)] if alternate else [])+a[2:]
                span = s._hybrid_negative_edit(text, full, code)
                self.assertEqual(core.hybrid_protected(text, full, text, 2000,a,b,span),(800,1120))

                def packet(words):
                    return [SimpleNamespace(text=w,t0_ms=lo,t1_ms=hi,p=p) for w,lo,hi,p in words]
                st, reg = (text,code,.99), (full,code,.98)
                x, y = [(packet(a),text)], [(packet(b),full)]
                self.assertEqual(s._hybrid_gap(st,reg,x,y,2*s.SR), st)
                self.assertIsNone(s._hybrid_gap(st,reg,x,y,2*s.SR,SimpleNamespace(_diar_gap=True)))
                self.assertIsNone(s._hybrid_gap(st,reg,[(packet(a),head)],y,2*s.SR))
                self.assertIsNone(s._hybrid_gap((text,code,.89),reg,x,y,2*s.SR))

    def test_no_shortcut_on_unstable_or_ambiguous_words(self):
        st,full = Polarity.lines('ru')
        head,word,tail,_ = NEGATIVE_EDITS['ru']
        a = [(head,80,720,.99),(word,800,1120,.99),(tail,1200,1800,.99)]
        b = a[:1]+a[2:]
        span = s._hybrid_negative_edit(st,full,'ru')
        for args in [
            (st,full,head,2000,a,b,span), (st,full,st,2000,a,b,(0,0)),
            (st,full,st,2000,a,b,(0,2**31)), (st,full,st,1,a,b,span),
            (st,full,st,2000,a[:1]+[(word,800,1120,.94)]+a[2:],b,span),
            (st,full,st,2000,a[:1]+[(word,800,1120,float('nan'))]+a[2:],b,span),
            (st,full,st,2000,a,b[:1]+[(tail,860,1800,.99)],span),
            (st,full,st,2000,a,[(head,80,360,.99)]+b[1:],span),
            (st,full,st,2000,[(head+word,80,1120,.99),a[-1]],b,span),
            (st,full,st,2000,a,[(head+tail,80,1800,.99)],span),
        ]:
            self.assertIsNone(core.hybrid_protected(*args))
        self.assertIsNone(self.gap(a=a, b=b))

    def finalize(self, a, b, mode, stable=None):
        class BeforeDisplay(Exception):
            pass

        def packet(tokens):
            return SimpleNamespace(tokens=[
                SimpleNamespace(text=w, t0_ms=x, t1_ms=y, p=p) for w,x,y,p in tokens])

        text, full = (' '.join(v[0] for v in seq) for seq in (a,b))
        pcm = np.arange(120*512,dtype='f')/1.e6
        engine = ne.NemotronASR.__new__(ne.NemotronASR)
        engine.cancel_preview = Mock()

        def advance(channel, final):
            self.assertTrue(final)
            if mode != 'no_evidence':
                ne._capture_tokens(packet(a), text if stable is None else stable)
            return True

        def read(audio, pin):
            ne._capture_tokens(packet(b))
            if mode == 'ambiguous':
                ne._capture_tokens(packet(b))
            return full, pin, .98

        t = SimpleNamespace(pool=None,engine=engine,lo=0,seconds=3.84,cost=.12,base=a[0][0],
                            advance=advance,candidate=Mock(return_value=(text,'en',.97)))
        ch=s.Channel.__new__(s.Channel)
        ch.__dict__.update(utt_id='probe',_hybrid=t,buf=list(pcm.reshape(-1,512)),
            buf_n=pcm.size,voiced_n=100,rec_blocks=45,role='shared',shared=True,
            vis=True,vis_dead=False,last_lang='en',aux=True,
            rec_lang='en',rec_text=a[0][0],last_prob=.99,resolved='client',
            _claim=Mock(),_sp_snapshot=Mock(),_window=lambda:pcm,_own=True,diar=None,
            diar_ov=1. if mode=='overlap' else 0.,stop_evt=Event(),_quiet_level=Mock(return_value=None),
            _is_quiet=Mock(return_value=False),_asr_pin=Mock(side_effect=read),
            _resolve_role=lambda lang:'client',_pair_role=lambda:None)
        with patch.object(s,'asr',engine), patch.object(s,'dlg_log'), \
             patch.object(s,'asr_on_card',return_value=True), patch.object(s,'overloaded',return_value=False), \
             patch.multiple(s.sess,staff_lang='ja',cust_lang='en',mic_profile='dual_omni'), \
             patch.object(s.Channel,'_whole_input',lambda c,x,count:x.copy() if mode=='changed' else x), \
             patch.object(s.hub,'broadcast'), patch.object(s,'strip_bubble_foreign',side_effect=BeforeDisplay) as show:
            with self.assertRaises(BeforeDisplay):
                s.Channel.do_final(ch)
        ch._asr_pin.assert_called_once()
        engine.cancel_preview.assert_called_once_with(t)
        self.assertIsNone(ch._hybrid)
        return show.call_args.args[0]

    def test_finalizer_never_joins_mics_or_needs_an_extra_pass(self):
        end = [('after',1600,1920,.99),('checkout',2000,2400,.98)]
        a, b = self.a + end, self.b + end
        text, full = (' '.join(v[0] for v in seq) for seq in (a,b))
        for mode in ('normal', 'changed', 'overlap', 'ambiguous', 'no_evidence'):
            with self.subTest(mode=mode):
                self.assertEqual(self.finalize(a,b,mode), text if mode=='normal' else full)

    def test_second_negative_survives_the_actual_final_choice(self):
        a = [('There is no fee.',80,640,.99),('Please',720,920,.99),
             ('do',960,1120,.98),('not',1160,1360,.99),('pay today.',1440,1980,.99)]
        b = a[:2]+a[-1:]
        text, full = (' '.join(v[0] for v in seq) for seq in (a,b))
        self.assertEqual(self.finalize(a,b,'normal'),text)
        # An unconfirmed draft, another source or overlapping speech cannot veto a correction.
        self.assertEqual(self.finalize(a,b,'normal',stable=a[0][0]),full)
        for mode in ('changed','overlap','ambiguous','no_evidence'):
            with self.subTest(mode=mode):
                self.assertEqual(self.finalize(a,b,mode),full)

    def test_one_proven_gap_must_not_restore_an_unrelated_second_gap(self):
        extra = [('without',1600,1850,.68), ('payment',1880,2080,.60)]
        end = [('downtown',2160,2480,.98)]
        self.assertIsNone(self.gap(a=self.a+extra+end,b=self.b+end,ms=2600))
        self.assertIsNone(self.gap(a=self.a+[('no',1600,1920,.70)]+end,b=self.b+end,ms=2600))
        # Keep the unrelated content of the ordinary read, too.
        suffix = [('after',2600,2860,.99), ('checkout',3000,3220,.99)]
        self.assertIsNone(self.gap(a=self.a+end+suffix,b=self.b+[('not',1600,1920,.97)]+end+suffix,ms=3400))
        self.assertEqual(self.gap(a=self.a+end,b=self.b+end,ms=2600), (480,1040))

    def test_only_a_confirmed_last_sentence_can_follow_a_corrected_prefix(self):
        a = [('East',0,80,.99),('terminal.',80,320,.99),('Please',480,720,.96),
             ('collect',800,1040,.98),('luggage',1120,1300,.99),('tomorrow.',1400,1630,.98)]
        b = [('West',0,80,.99),('terminal',80,320,.99),a[-1]]
        stream = 'East terminal. Please collect luggage tomorrow.'
        full = 'West terminal tomorrow.'
        output = 'West terminal. Please collect luggage tomorrow.'
        def restore(x=stream, y=full, stable=stream):
            return core.hybrid_gap(x,y,stable,1800,a,b)

        self.assertEqual(restore(), (480,1300,output))
        self.assertIsNone(restore(stable=stream.replace('. ', ', ')))
        self.assertIsNone(restore(stream.replace('. ', ', ')))
        self.assertIsNone(restore(stream[:-1],stable=stream[:-1]))
        self.assertIsNone(restore(stream.replace('collect ', 'collect. ')))
        self.assertIsNone(restore(y=full.replace('terminal ', 'terminal: ')))
        def packet(rows):
            return [([SimpleNamespace(text=w,t0_ms=x,t1_ms=y,p=p) for w,x,y,p in rows],stream)]
        args = ((stream,'en',.97), (full,'en',.96), packet(a), packet(b), 2*s.SR)
        self.assertEqual(s._hybrid_gap(*args), (output,'en',.96))
        with patch.object(s, 'text_lang_proof', return_value=False):
            self.assertIsNone(s._hybrid_gap(*args))
        with patch.object(s, 'text_garbage', return_value=True):
            self.assertIsNone(s._hybrid_gap(*args))

    def test_confirmed_gap_cannot_override_a_separate_correction(self):
        # The time evidence covers "collect luggage" only. It says nothing
        # about a one-letter distinction in the terminal, direction or name.
        def tail(word):
            return [('at',1600,1920,.99), (word,2080,2400,.99),
                    ('terminal',2480,2800,.99), ('please',2880,3210,.99)]

        for first, second in [('east','west'), ('gateA','gateB'), ('May','day'), ('one','none')]:
            with self.subTest(first=first, second=second):
                self.assertIsNone(self.gap(a=self.a+tail(first), b=self.b+tail(second), ms=3400))
        self.assertEqual(self.gap(a=self.a+tail('east'), b=self.b+tail('East.'), ms=3400),
                         (480,1040))
        self.assertIsNone(self.gap(a=[('east',0,80,.99)]+self.a,
                                   b=[('west',0,80,.99)]+self.b))

    def test_never_swallow_a_correction_or_ending(self):
        self.assertIsNone(self.gap(stable='please collect luggage'))
        self.assertIsNone(self.gap(stable=''))
        self.assertIsNone(self.gap(stable='please collect bags tomorrow'))
        self.assertIsNone(self.gap(b=self.b+[('evening',1600,1760,.96)]))
        self.assertIsNone(self.gap(b=self.a[:1]+[('check',440,960,.98)]+self.a[-1:]))
        self.assertIsNone(self.gap(b=self.a[:1]))
        self.assertIsNone(self.gap(a=self.a[:1]+[('123456',480,720,.98)]+self.a[2:]))
        repeated = [self.a[0],*self.a[1:3], ('collect',1120,1360,.96),
                    ('luggage',1360,1520,.98), ('tomorrow',1600,1760,.99)]
        self.assertIsNone(self.gap(a=repeated, b=repeated[:1]+repeated[3:]))

    def test_absent_inconsistent_or_untrustworthy_data(self):
        self.assertIsNone(self.gap(ms=22001))
        self.assertIsNone(self.gap(a=[]))
        self.assertIsNone(self.gap(full='please arrive tomorrow'))
        self.assertIsNone(self.gap(stream='please collect bags tomorrow'))
        for token in [('collect',-1,720,.97),('collect',400,399,.99),('collect',400,3000,.99),
                      ('collect',400,720,.5),('collect',400,720,float('nan')),
                      ('collect',400,720,float('inf')),('collect',10,720,.99),
                      ('collect',480,1360,.99)]:  # end backs up inside the omission
            self.assertIsNone(self.gap(a=self.a[:1]+[token]+self.a[2:]))
        self.assertIsNone(self.gap(b=[('please',80,880,.99),self.a[-1]]))
        self.assertIsNone(self.gap(b=[self.a[0],('tomorrow',1440,1520,.99)]))


if __name__ == '__main__':
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        sys.exit(1)
    print("Hybrid checks OK")
