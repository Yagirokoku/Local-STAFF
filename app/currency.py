# -*- coding: utf-8 -*-
""
from __future__ import annotations

CURRENCIES: dict[str, dict] = {
    "JPY": {"name_ru": "японская йена", "name_en": "Japanese yen",
            "symbol": "¥",

            "words": "円 えん yen йена йены йен йену йеной иен"},
    "USD": {"name_ru": "доллар США", "name_en": "US dollar",
            "symbol": "$", "words": "доллар dollars ドル"},
    "EUR": {"name_ru": "евро", "name_en": "euro",
            "symbol": "€", "words": "евро euros ユーロ"},
    "GBP": {"name_ru": "фунт стерлингов", "name_en": "British pound",
            "symbol": "£", "words": "фунт pounds 英ポンド"},
    "CHF": {"name_ru": "швейцарский франк", "name_en": "Swiss franc",
            "symbol": "CHF", "words": "франк francs フラン"},
    "RUB": {"name_ru": "рубль", "name_en": "Russian ruble",
            "symbol": "₽", "words": "рубль rubles ルーブル"},
    "UAH": {"name_ru": "гривна", "name_en": "Ukrainian hryvnia",
            "symbol": "₴", "words": "гривна hryvnia"},
    "BRL": {"name_ru": "бразильский реал", "name_en": "Brazilian real",
            "symbol": "R$", "words": "реал reais"},
    "CNY": {"name_ru": "китайский юань", "name_en": "Chinese yuan",
            "symbol": "¥", "words": "юань yuan 元 人民元"},
    "KRW": {"name_ru": "южнокорейская вона", "name_en": "South Korean won",
            "symbol": "₩", "words": "вона won 韓国ウォン"},
    "VND": {"name_ru": "вьетнамский донг", "name_en": "Vietnamese dong",
            "symbol": "₫", "words": "донг dong"},
    "THB": {"name_ru": "тайский бат", "name_en": "Thai baht",
            "symbol": "฿", "words": "бат baht"},
    "IDR": {"name_ru": "индонезийская рупия", "name_en": "Indonesian rupiah",
            "symbol": "Rp", "words": "рупия rupiah"},
    "MYR": {"name_ru": "малайзийский ринггит", "name_en": "Malaysian ringgit",
            "symbol": "RM", "words": "ринггит ringgit"},
    "PHP": {"name_ru": "филиппинское песо", "name_en": "Philippine peso",
            "symbol": "₱", "words": "песо peso"},
    "INR": {"name_ru": "индийская рупия", "name_en": "Indian rupee",
            "symbol": "₹", "words": "рупия rupee"},
    "BDT": {"name_ru": "бангладешская така", "name_en": "Bangladeshi taka",
            "symbol": "৳", "words": "така taka"},
    "PKR": {"name_ru": "пакистанская рупия", "name_en": "Pakistani rupee",
            "symbol": "₨", "words": "рупия rupee"},
    "NPR": {"name_ru": "непальская рупия", "name_en": "Nepalese rupee",
            "symbol": "Rs", "words": "рупия rupee"},
    "LKR": {"name_ru": "рупия Шри-Ланки", "name_en": "Sri Lankan rupee",
            "symbol": "Rs", "words": "рупия rupee"},
    "MMK": {"name_ru": "мьянманский кьят", "name_en": "Myanmar kyat",
            "symbol": "K", "words": "кьят kyat"},
    "KHR": {"name_ru": "камбоджийский риель", "name_en": "Cambodian riel",
            "symbol": "៛", "words": "риель riel"},
    "LAK": {"name_ru": "лаосский кип", "name_en": "Lao kip",
            "symbol": "₭", "words": "кип kip"},
    "MNT": {"name_ru": "монгольский тугрик", "name_en": "Mongolian tugrik",
            "symbol": "₮", "words": "тугрик tugrik"},
    "KZT": {"name_ru": "казахстанский тенге", "name_en": "Kazakhstani tenge",
            "symbol": "₸", "words": "тенге tenge"},
    "UZS": {"name_ru": "узбекский сум", "name_en": "Uzbekistani som",
            "symbol": "so'm", "words": "сум som"},
    "AZN": {"name_ru": "азербайджанский манат", "name_en": "Azerbaijani manat",
            "symbol": "₼", "words": "манат manat"},
    "TRY": {"name_ru": "турецкая лира", "name_en": "Turkish lira",
            "symbol": "₺", "words": "лира lira 新トルコリラ"},
    "IRR": {"name_ru": "иранский риал", "name_en": "Iranian rial",
            "symbol": "﷼", "words": "риал rial туман"},
    "PLN": {"name_ru": "польский злотый", "name_en": "Polish zloty",
            "symbol": "zł", "words": "злотый zloty"},
    "CZK": {"name_ru": "чешская крона", "name_en": "Czech koruna",
            "symbol": "Kč", "words": "крона koruna"},
    "HUF": {"name_ru": "венгерский форинт", "name_en": "Hungarian forint",
            "symbol": "Ft", "words": "форинт forint"},
    "SEK": {"name_ru": "шведская крона", "name_en": "Swedish krona",
            "symbol": "kr", "words": "крона krona"},
    "ILS": {"name_ru": "израильский шекель", "name_en": "Israeli shekel",
            "symbol": "₪", "words": "шекель shekel"},
    "AED": {"name_ru": "дирхам ОАЭ", "name_en": "UAE dirham",
            "symbol": "د.إ", "words": "дирхам dirham"},
    "SAR": {"name_ru": "саудовский риал", "name_en": "Saudi riyal",
            "symbol": "﷼", "words": "риал riyal"},
    "SGD": {"name_ru": "сингапурский доллар", "name_en": "Singapore dollar",
            "symbol": "S$", "words": "доллар dollar Sドル"},
    "AUD": {"name_ru": "австралийский доллар", "name_en": "Australian dollar",
            "symbol": "A$", "words": "доллар dollar豪ドル"},
    "TZS": {"name_ru": "танзанийский шиллинг", "name_en": "Tanzanian shilling",
            "symbol": "TSh", "words": "шиллинг shilling"},
    "KES": {"name_ru": "кенийский шиллинг", "name_en": "Kenyan shilling",
            "symbol": "KSh", "words": "шиллинг shilling"},
}

TOP_CURS: list[str] = [
    "JPY", "USD", "EUR", "GBP", "CNY", "KRW", "RUB", "UAH", "TRY", "INR",
    "VND", "THB", "PHP", "IDR", "MYR", "SGD", "AUD", "CHF", "BRL", "ILS"
]

CUR_NAMES: dict[str, dict[str, str]] = {
    "JPY": {"ar": "ين", "cs": "jen", "de": "Yen", "en": "yen", "es": "yen",
        "fa": "ین", "fil": "yen", "fr": "yen", "hi": "येन", "id": "yen",
        "it": "yen", "ja": "円", "ko": "엔화", "ms": "yen", "nl": "yen",
        "pl": "jen", "pt": "iene", "ru": "йена", "th": "เยน", "tr": "yen",
        "vi": "yên", "zh": "日元"},
    "USD": {"ar": "دولار", "cs": "dolar", "de": "Dollar", "en": "dollar",
        "es": "dólar", "fa": "دلار", "fil": "dolyar Amerikano",
        "fr": "dollar", "hi": "डॉलर", "id": "dolar AS", "it": "dollaro",
        "ja": "米ドル", "ko": "미국 달러", "ms": "dolar Amerika", "nl": "dollar",
        "pl": "dolar", "pt": "dólar", "ru": "доллар", "th": "ดอลลาร์สหรัฐ",
        "tr": "dolar", "vi": "đô la Mỹ", "zh": "美元"},
    "EUR": {"ar": "يورو", "cs": "euro", "de": "Euro", "en": "euro",
        "es": "euro", "fa": "یورو", "fil": "euro", "fr": "euro", "hi": "यूरो",
        "id": "euro", "it": "euro", "ja": "ユーロ", "ko": "유로", "ms": "euro",
        "nl": "euro", "pl": "euro", "pt": "euro", "ru": "евро", "th": "ยูโร",
        "tr": "euro", "vi": "euro", "zh": "欧元"},
    "GBP": {"ar": "جنيه إسترليني", "cs": "libra", "de": "Pfund",
        "en": "pound", "es": "libra", "fa": "پوند", "fil": "pound",
        "fr": "livre", "hi": "पाउंड", "id": "pound", "it": "libbra",
        "ja": "ポンド", "ko": "파운드", "ms": "paun", "nl": "pond", "pl": "funt",
        "pt": "libra", "ru": "фунт", "th": "ปอนด์", "tr": "sterlin",
        "vi": "bảng Anh", "zh": "英镑"},
    "CNY": {"ar": "يوان", "cs": "jüan", "de": "Yuan", "en": "yuan",
        "es": "yuan", "fa": "یوان", "fil": "yuan", "fr": "yuan", "hi": "युआन",
        "id": "yuan", "it": "yuan", "ja": "人民元", "ko": "위안", "ms": "yuan",
        "nl": "yuan", "pl": "juan", "pt": "yuan", "ru": "юань", "th": "หยวน",
        "tr": "yuan", "vi": "nhân dân tệ", "zh": "人民币"},
    "KRW": {"ar": "وون", "cs": "won", "de": "Won", "en": "won", "es": "won",
        "fa": "وون", "fil": "won", "fr": "won", "hi": "वोन", "id": "won",
        "it": "won", "ja": "ウォン", "ko": "원화", "ms": "won", "nl": "won",
        "pl": "won", "pt": "won", "ru": "вона", "th": "วอน", "tr": "won",
        "vi": "won", "zh": "韩元"},
    "RUB": {"ar": "روبل", "cs": "rubl", "de": "Rubel", "en": "ruble",
        "es": "rublo", "fa": "روبل", "fil": "ruble", "fr": "rouble",
        "hi": "रूबल", "id": "rubel", "it": "rublo", "ja": "ルーブル", "ko": "루블",
        "ms": "ruble", "nl": "roebel", "pl": "rubel", "pt": "rublo",
        "ru": "рубль", "th": "รูเบิล", "tr": "ruble", "vi": "rúp Nga",
        "zh": "卢布"},
    "UAH": {"ar": "هريفنيا", "cs": "hryvna", "de": "Hrywnja", "en": "hryvnia",
        "es": "grivna", "fa": "گریونا", "fil": "hryvnia", "fr": "hryvnia",
        "hi": "ग्रिवना", "id": "hryvnia", "it": "grivnia", "ja": "フリヴニャ",
        "ko": "흐리우냐", "ms": "hryvnia", "nl": "hryvnja", "pl": "hrywna",
        "pt": "grívnia", "ru": "гривна", "th": "ฮรีฟเนีย", "tr": "grivna",
        "vi": "hryvnia", "zh": "格里夫纳"},
    "TRY": {"ar": "ليرة تركية", "cs": "turecká lira", "de": "Lira",
        "en": "lira", "es": "lira turca", "fa": "لیر", "fil": "lira",
        "fr": "livre turque", "hi": "लिरा", "id": "lira", "it": "lira turca",
        "ja": "トルコリラ", "ko": "리라", "ms": "lira", "nl": "Turkse lira",
        "pl": "lira turecka", "pt": "lira turca", "ru": "лира", "th": "ลีรา",
        "tr": "lira", "vi": "lira", "zh": "里拉"},
    "INR": {"ar": "روبية", "cs": "rupie", "de": "Rupie", "en": "rupee",
        "es": "rupia", "fa": "روپیه", "fil": "rupe India", "fr": "roupie",
        "hi": "रुपया", "id": "rupee India", "it": "rupia", "ja": "ルピー",
        "ko": "루피", "ms": "rupee India", "nl": "roepie", "pl": "rupia",
        "pt": "rúpia", "ru": "рупия", "th": "รูปี", "tr": "rupi",
        "vi": "rupee", "zh": "卢比"},
    "VND": {"ar": "دونغ", "cs": "dong", "de": "Dong", "en": "dong",
        "es": "dong", "fa": "دونگ", "fil": "dong", "fr": "dong", "hi": "डोंग",
        "id": "dong", "it": "dong", "ja": "ドン", "ko": "동", "ms": "dong",
        "nl": "dong", "pl": "dong", "pt": "dongue", "ru": "донг", "th": "ดอง",
        "tr": "dong", "vi": "đồng", "zh": "越南盾"},
    "THB": {"ar": "بات", "cs": "baht", "de": "Baht", "en": "baht",
        "es": "baht", "fa": "بات", "fil": "baht", "fr": "baht", "hi": "बाथ",
        "id": "baht", "it": "baht", "ja": "バーツ", "ko": "바트", "ms": "baht",
        "nl": "baht", "pl": "bat", "pt": "baht", "ru": "бат", "th": "บาท",
        "tr": "baht", "vi": "baht", "zh": "泰铢"},
    "PHP": {"ar": "بيزو", "cs": "peso", "de": "Peso", "en": "peso",
        "es": "peso", "fa": "پزو", "fil": "piso", "fr": "peso", "hi": "पेसो",
        "id": "piso", "it": "peso", "ja": "ペソ", "ko": "페소", "ms": "piso",
        "nl": "peso", "pl": "peso", "pt": "peso", "ru": "песо", "th": "เปโซ",
        "tr": "peso", "vi": "piso", "zh": "比索"},
    "IDR": {"ar": "روبية إندونيسية", "cs": "rupie", "de": "Rupie",
        "en": "rupiah", "es": "rupia", "fa": "روپیه اندونزی", "fil": "rupia",
        "fr": "roupie", "hi": "इंडोनेशियाई रुपया", "id": "rupiah",
        "it": "rupia", "ja": "ルピア", "ko": "루피아", "ms": "rupiah",
        "nl": "roepie", "pl": "rupia", "pt": "rúpia",
        "ru": "индонезийская рупия", "th": "รูเปียะ",
        "tr": "Endonezya rupisi", "vi": "rupiah", "zh": "印尼盾"},
    "MYR": {"ar": "رينغيت", "cs": "ringgit", "de": "Ringgit", "en": "ringgit",
        "es": "ringgit", "fa": "رینگیت", "fil": "ringgit", "fr": "ringgit",
        "hi": "रिंगित", "id": "ringgit", "it": "ringgit", "ja": "リンギット",
        "ko": "링깃", "ms": "ringgit", "nl": "ringgit", "pl": "ringgit",
        "pt": "ringgit", "ru": "ринггит", "th": "ริงกิต", "tr": "ringgit",
        "vi": "ringgit", "zh": "林吉特"},
    "SGD": {"ar": "دولار سنغافوري", "cs": "dolar", "de": "Dollar",
        "en": "Singapore dollar", "es": "dólar", "fa": "دلار سنگاپور",
        "fil": "dolyar Singapore", "fr": "dollar", "hi": "सिंगापुर डॉलर",
        "id": "dolar Singapura", "it": "dollaro", "ja": "シンガポールドル",
        "ko": "싱가포르 달러", "ms": "dolar Singapura", "nl": "dollar",
        "pl": "dolar", "pt": "dólar", "ru": "сингапурский доллар",
        "th": "ดอลลาร์สิงคโปร์", "tr": "Singapur doları",
        "vi": "đô la Singapore", "zh": "新加坡元"},
    "AUD": {"ar": "دولار أسترالي", "cs": "dolar", "de": "Dollar",
        "en": "Australian dollar", "es": "dólar", "fa": "دلار استرالیا",
        "fil": "dolyar Australia", "fr": "dollar", "hi": "ऑस्ट्रेलियाई डॉलर",
        "id": "dolar Australia", "it": "dollaro", "ja": "オーストラリアドル",
        "ko": "호주 달러", "ms": "dolar Australia", "nl": "dollar", "pl": "dolar",
        "pt": "dólar", "ru": "австралийский доллар",
        "th": "ดอลลาร์ออสเตรเลีย", "tr": "Avustralya doları",
        "vi": "đô la Úc", "zh": "澳元"},
    "CHF": {"ar": "فرنك سويسري", "cs": "frank", "de": "Franken",
        "en": "Swiss franc", "es": "franco", "fa": "فرانک سوئیس",
        "fil": "franc Swiss", "fr": "franc", "hi": "स्विस फ्रैंक",
        "id": "franc Swiss", "it": "franco", "ja": "スイスフラン", "ko": "스위스 프랑",
        "ms": "franc Switzerland", "nl": "frank", "pl": "frank",
        "pt": "franco", "ru": "швейцарский франк", "th": "ฟรังก์สวิส",
        "tr": "İsviçre frangı", "vi": "franc Thụy Sĩ", "zh": "瑞郎"},
    "BRL": {"ar": "ريال برازيلي", "cs": "real", "de": "Real", "en": "real",
        "es": "real", "fa": "رئال برزیل", "fil": "real", "fr": "réal",
        "hi": "ब्राज़ीली रियल", "id": "real", "it": "real", "ja": "レアル",
        "ko": "헤알", "ms": "real", "nl": "real", "pl": "real", "pt": "real",
        "ru": "реал", "th": "เรียล", "tr": "Brezilya reali", "vi": "real",
        "zh": "雷亚尔"},
    "ILS": {"ar": "شيكل", "cs": "shekel", "de": "Schekel", "en": "shekel",
        "es": "séquel", "fa": "شکل", "fil": "shekel", "fr": "shekel",
        "hi": "शेकेल", "id": "shekel", "it": "shekel", "ja": "シェケル",
        "ko": "셰켈", "ms": "shekel", "nl": "shekel", "pl": "szekel",
        "pt": "shequel", "ru": "шекель", "th": "เชเกล", "tr": "şekel",
        "vi": "shekel", "zh": "谢克尔"},
}

LANG_CUR: dict[str, str] = {
    "ja": "JPY", "en": "USD", "ru": "RUB",
    "de": "EUR", "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR",
    "ro": "EUR", "el": "EUR", "pl": "PLN", "cs": "CZK", "hu": "HUF",
    "sv": "SEK", "tr": "TRY", "fa": "IRR", "ar": "USD", "he": "ILS",
    "kk": "KZT", "uz": "UZS", "mn": "MNT", "az": "AZN", "sw": "TZS",
    "si": "LKR", "ne": "NPR", "my": "MMK", "km": "KHR", "lo": "LAK",
    "th": "THB", "vi": "VND", "id": "IDR", "ms": "MYR", "fil": "PHP",
    "hi": "INR", "bn": "BDT", "ur": "PKR", "ko": "KRW", "zh": "CNY",
    "pt": "BRL",
}

def cur_for_lang(lang: str, default: str = "USD") -> str:
    ""
    return LANG_CUR.get(str(lang or "").lower().split("-")[0], default)

def mt_hint(code: str, fam: str, policy: str = "auto") -> str:
    ""
    code = str(code or "").upper()
    c = CURRENCIES.get(code)
    if not c or policy == "false":
        return ""
    if policy == "auto" and fam == "hy":
        return ""
    if fam == "hy":
        return (f"(Note: an amount without a stated currency is in "
                f"{c['name_en']} ({code}). Do not translate this note.)")
    return (f"\n\nЕсли валюта в тексте не названа, это {c['name_ru']} "
            f"({code}, {c['symbol']}). Эту строку не переводи.")
# ---------------------------------------------------------------------------

import re

_CONFUSERS: dict[str, tuple[str, str]] = {
    "JPY": (r"юен\w*|иен\w*|юан\w*|юнит\w*", "йен"),
}

_CYR_RE = re.compile(r"[А-Яа-яЁё]")
_DYUIM_RE = re.compile("дюйм")

_NUMW = (r"од(?:ин|на|но|ной|ной|ни)?\w*|дв[ае]\w*|двух|двум\w*|двумя|"
         r"тр[её]\w*|три\w*|трем|тремя|четыр\w*|пят[ьие]\w*|шест[ьи]\w*|"
         r"сем[ьи]\w*|восемь\w*|восьм[ьи]\w*|девять\w*|девят[ьи]\w*|"
         r"десят[ьи]\w*|десяти?|[оо]динадцать\w*|[дд]венадцать\w*|"
         r"тринадцать\w*|четырнадцать\w*|пятнадцать\w*|шестнадцать\w*|"
         r"семнадцать\w*|восемнадцать\w*|девятнадцать\w*|двадцать\w*|"
         r"тридцать\w*|сорок\w*|пятьдесят\w*|пятидесят\w*|шестьдесят\w*|"
         r"шестидесят\w*|семьдесят\w*|семидесят\w*|восемьдесят\w*|"
         r"восьмидесят\w*|девяност\w*|ст[оа](?![\w])|сот\w*|двест[иа]\w*|"
         r"двухсот\w*|двумяст\w*|трист[аи]?\w*|тр[её]хсот\w*|"
         r"четырест\w*|пятьсот\w*|пятист\w*|шестьсот\w*|шестист\w*|"
         r"семьсот\w*|семист\w*|восемьсот\w*|восьмист\w*|девятьсот\w*|"
         r"девятисот\w*|тысяч\w*|тыщ\w*|тыс(?![\w])|миллион\w*|"
         r"милион\w*|миллиард\w*")
_NUM_RE = re.compile(r"\d|(?<![\w])(?:" + _NUMW + r")")
_DIM_RE = re.compile(r"(?<![А-Яа-яЁё])(на\s+(?:\d{1,2}|одиннадцать|"
                     r"двенадцать|тринадцать|четырнадцать|пятнадцать|"
                     r"шестнадцать|семнадцать)(?![\w])\s+)(?:юен\w*|иен\w*)")

def post_fix(text: str, code: str) -> str:
    ""
    code = str(code or "").upper()
    conf = _CONFUSERS.get(code)
    if not conf or not text:
        return text
    alt, target = conf
    conf_re = re.compile(r"(?<![А-Яа-яЁё])(?:" + alt + r")(?![А-Яа-яЁё])")
    out: list[str] = []
    for frag in re.split(r"([.!?\n;:])", text):
        if not frag or not _CYR_RE.search(frag):
            out.append(frag)
            continue
        if _DYUIM_RE.search(frag) or not _NUM_RE.search(frag):
            out.append(frag)
            continue
        frag = _DIM_RE.sub(r"\1дюймов", frag)
        out.append(conf_re.sub(target, frag))
    return "".join(out)

# ---------------------------------------------------------------------------

#

# ---------------------------------------------------------------------------

MAX_ASR_WORDS = 10

MAX_ASR_LEN = 24
MAX_INFL = 4

_INFLECT: dict[str, dict[str, list[str]]] = {
    "JPY": {"ru": ["йена", "йены", "йен",
                    "йенов", "йену", "йеной"]},
    "CNY": {"ru": ["юань", "юаня", "юаней"]},
    "RUB": {"ru": ["рубль", "рубля", "рублей"]},
}

def asr_words(code: str, langs) -> list[str] | None:
    ""
    code = str(code or "").upper()
    c = CURRENCIES.get(code)
    if not c:
        return None
    out: list[str] = []

    def put(w: str):
        w = str(w or "").strip()
        if w and len(w) <= MAX_ASR_LEN and w not in out:
            out.append(w)

    seen: set[str] = set()
    for lang in (langs or []):
        l = str(lang or "").lower().split("-")[0]
        if l in seen:
            continue
        seen.add(l)
        for w in _INFLECT.get(code, {}).get(l, [])[:MAX_INFL]:
            put(w)
        put(CUR_NAMES.get(code, {}).get(l, ""))
    for w in str(c.get("words", "")).split():
        put(w)
    return out[:MAX_ASR_WORDS] or None

# ---------------------------------------------------------------------------

#

#

_FILL_NAMES: dict[str, dict[str, str]] = {
    "AED": {"en": "dirham", "ru": "дирхам",
            "pl": "dirham", "nl": "dirham", "cs": "dirham",
            "de": "Dirham", "es": "dirham", "pt": "dirham",
            "fr": "dirham", "it": "dirham", "tr": "dirhem",
            "vi": "dirham", "ja": "デイルハム",
            "zh": "迪拉姆", "ko": "디르함",
            "hi": "दिरहम", "ar": "درهم"},
    "AZN": {"en": "manat", "ru": "манат",
            "pl": "manat", "nl": "manat", "cs": "manat",
            "de": "Manat", "es": "manato", "pt": "manat",
            "fr": "manat", "it": "manat", "tr": "manat",
            "vi": "manat", "ja": "マナト",
            "zh": "马纳特", "ko": "마나트",
            "hi": "मनत", "ar": "مانات"},
    "BDT": {"en": "taka", "ru": "така",
            "pl": "taka", "nl": "taka", "cs": "taka",
            "de": "Taka", "es": "taka", "pt": "taka",
            "fr": "taka", "it": "taka", "tr": "taka",
            "vi": "taka", "ja": "タカ", "zh": "塔卡",
            "ko": "타카", "hi": "टका",
            "ar": "تاكا"},
    "CZK": {"en": "koruna", "ru": "крона",
            "pl": "koruna", "nl": "kroon", "cs": "koruna",
            "de": "Krone", "es": "corona", "pt": "coroa",
            "fr": "couronne", "it": "corona", "tr": "korona",
            "vi": "koruna", "ja": "クロナ",
            "zh": "克朗", "ko": "코루나",
            "hi": "करोना",
            "ar": "كرونا"},
    "HUF": {"en": "forint", "ru": "форинт",
            "pl": "forint", "nl": "forint", "cs": "forint",
            "de": "Forint", "es": "forín", "pt": "fórint",
            "fr": "forint", "it": "fiorino", "tr": "forint",
            "vi": "forint", "ja": "フォリン",
            "zh": "福林", "ko": "포린트",
            "hi": "फोरिंट",
            "ar": "فورنت"},
    "IRR": {"en": "rial", "ru": "риал",
            "pl": "rial", "nl": "rial", "cs": "rial",
            "de": "Rial", "es": "rial", "pt": "rial",
            "fr": "rial", "it": "rial", "tr": "riyal",
            "vi": "rial", "ja": "リアル",
            "zh": "里亚尔", "ko": "리얼",
            "hi": "रियाल",
            "ar": "ريال"},
    "KES": {"en": "shilling", "ru": "шиллинг",
            "pl": "szyling", "nl": "shilling", "cs": "šilink",
            "de": "Schilling", "es": "chelín", "pt": "xelim",
            "fr": "shilling", "it": "scellino", "tr": "şilin",
            "vi": "shilling", "ja": "シリング",
            "zh": "先令", "ko": "실링",
            "hi": "शिलिंग",
            "ar": "شلن"},
    "KHR": {"en": "riel", "ru": "риель",
            "pl": "riel", "nl": "riel", "cs": "riel",
            "de": "Riel", "es": "riel", "pt": "riel",
            "fr": "riel", "it": "riel", "tr": "riel",
            "vi": "riel", "ja": "リエル",
            "zh": "瑞尔", "ko": "리얼",
            "hi": "रियल", "ar": "رييل"},
    "KZT": {"en": "tenge", "ru": "тенге",
            "pl": "tenge", "nl": "tenge", "cs": "tenge",
            "de": "Tenge", "es": "tenge", "pt": "tenge",
            "fr": "tenge", "it": "tenge", "tr": "tenge",
            "vi": "tenge", "ja": "テンゲ",
            "zh": "坚戈", "ko": "텐게",
            "hi": "तेंगे",
            "ar": "تينغه"},
    "LAK": {"en": "kip", "ru": "кип",
            "pl": "kip", "nl": "kip", "cs": "kip",
            "de": "Kip", "es": "kip", "pt": "kip",
            "fr": "kip", "it": "kip", "tr": "kip",
            "vi": "kip", "ja": "キップ",
            "zh": "基普", "ko": "킴프",
            "hi": "किप", "ar": "كيب"},
    "LKR": {"en": "rupee", "ru": "рупия",
            "pl": "rupee", "nl": "roepia", "cs": "rupia",
            "de": "Rupie", "es": "rupia", "pt": "rupia",
            "fr": "roupie", "it": "rupia", "tr": "rupi",
            "vi": "rupee", "ja": "ルピー",
            "zh": "卢比", "ko": "루피",
            "hi": "रुपिया",
            "ar": "روبية"},
    "MMK": {"en": "kyat", "ru": "кьят",
            "pl": "kyat", "nl": "kyat", "cs": "kyat",
            "de": "Kyat", "es": "kyat", "pt": "kyat",
            "fr": "kyat", "it": "kyat", "tr": "kyat",
            "vi": "kyat", "ja": "チャット",
            "zh": "缅元", "ko": "차트",
            "hi": "क्याट",
            "ar": "كيات"},
    "MNT": {"en": "tugrik", "ru": "тугрик",
            "pl": "tugrik", "nl": "tugrik", "cs": "tugrik",
            "de": "Tugrik", "es": "tugrik", "pt": "tugrik",
            "fr": "tougrik", "it": "tugrik", "tr": "tugrik",
            "vi": "tugrik", "ja": "トゥグリク",
            "zh": "图里里克", "ko": "투그릭",
            "hi": "तुगरिक",
            "ar": "توغريك"},
    "NPR": {"en": "rupee", "ru": "рупия",
            "pl": "rupee", "nl": "roepia", "cs": "rupia",
            "de": "Rupie", "es": "rupia", "pt": "rupia",
            "fr": "roupie", "it": "rupia", "tr": "rupi",
            "vi": "rupee", "ja": "ルピー",
            "zh": "卢比", "ko": "루피",
            "hi": "रुपिया",
            "ar": "روبية"},
    "PKR": {"en": "rupee", "ru": "рупия",
            "pl": "rupee", "nl": "roepia", "cs": "rupia",
            "de": "Rupie", "es": "rupia", "pt": "rupia",
            "fr": "roupie", "it": "rupia", "tr": "rupi",
            "vi": "rupee", "ja": "ルピー",
            "zh": "卢比", "ko": "루피",
            "hi": "रुपिया",
            "ar": "روبية"},
    "PLN": {"en": "zloty", "ru": "злотый",
            "pl": "złoty", "nl": "zloty", "cs": "zloty",
            "de": "Zloty", "es": "zloty", "pt": "zloty",
            "fr": "zloty", "it": "zloty", "tr": "zloty",
            "vi": "zloty", "ja": "ズワティ",
            "zh": "兹罗提", "ko": "즀로티",
            "hi": "ज़लोटी",
            "ar": "زلوتي"},
    "SAR": {"en": "riyal", "ru": "риал",
            "pl": "riyal", "nl": "riyal", "cs": "riyal",
            "de": "Riyal", "es": "rial", "pt": "rial",
            "fr": "riyal", "it": "riyal", "tr": "riyal",
            "vi": "riyal", "ja": "リヤル",
            "zh": "里亚尔", "ko": "리얼",
            "hi": "रियाल",
            "ar": "ريال"},
    "SEK": {"en": "krona", "ru": "крона",
            "pl": "krona", "nl": "krona", "cs": "krona",
            "de": "Krona", "es": "krona", "pt": "krona",
            "fr": "couronne", "it": "corona", "tr": "krona",
            "vi": "krona", "ja": "クローナ",
            "zh": "克朗", "ko": "크로나",
            "hi": "क्रोना",
            "ar": "كرونا"},
    "TZS": {"en": "shilling", "ru": "шиллинг",
            "pl": "szyling", "nl": "shilling", "cs": "šilink",
            "de": "Schilling", "es": "chelín", "pt": "xelim",
            "fr": "shilling", "it": "scellino", "tr": "şilin",
            "vi": "shilling", "ja": "シリング",
            "zh": "先令", "ko": "실링",
            "hi": "शिलिंग",
            "ar": "شلن"},
    "UZS": {"en": "som", "ru": "сум",
            "pl": "som", "nl": "som", "cs": "som",
            "de": "Sum", "es": "som", "pt": "som",
            "fr": "som", "it": "som", "tr": "som",
            "vi": "som", "ja": "ソム", "zh": "索姆",
            "ko": "손", "hi": "सोम",
            "ar": "سوم"},
}

_INFL_RU = {
    "AED": ["дирхам", "дирхама", "дирхамов"],
    "AUD": ["доллар", "доллара", "долларов"],
    "AZN": ["манат", "маната", "манатов"],
    "BDT": ["така", "таки", "так"],
    "BRL": ["реал", "реала", "реалов"],
    "CHF": ["франк", "франка", "франков"],
    "CZK": ["крона", "кроны", "крон"],
    "EUR": ["евро"],
    "GBP": ["фунт", "фунта", "фунтов"],
    "HUF": ["форинт", "форинта", "форинтов"],
    "IDR": ["рупия", "рупии", "рупий"],
    "ILS": ["шекель", "шекеля", "шекелей"],
    "INR": ["рупия", "рупии", "рупий"],
    "IRR": ["риал", "риала", "риалов"],
    "KES": ["шиллинг", "шиллинга", "шиллингов"],
    "KHR": ["риель", "риеля", "риелей"],
    "KRW": ["вона", "оны", "он"],
    "KZT": ["тенге"],
    "LAK": ["кип", "кипа", "кипов"],
    "LKR": ["рупия", "рупии", "рупий"],
    "MMK": ["кьят", "кьята", "кьятов"],
    "MNT": ["тугрик", "тугрика", "тугриков"],
    "MYR": ["ринггит", "ринггита", "ринггитов"],
    "NPR": ["рупия", "рупии", "рупий"],
    "PHP": ["песо"],
    "PKR": ["рупия", "рупии", "рупий"],
    "PLN": ["злотый", "злотого", "злотых"],
    "SAR": ["риал", "риала", "риалов"],
    "SEK": ["крона", "кроны", "крон"],
    "SGD": ["доллар", "доллара", "долларов"],
    "THB": ["бат", "бата", "батов"],
    "TRY": ["лира", "лиры", "лир"],
    "TZS": ["шиллинг", "шиллинга", "шиллингов"],
    "UAH": ["гривна", "гривны", "гривен"],
    "USD": ["доллар", "доллара", "долларов"],
    "UZS": ["сум", "сума", "сумов"],
    "VND": ["донг", "донга", "донгов"],
}

for _code, _d in _FILL_NAMES.items():
    CUR_NAMES.setdefault(_code, {}).update(_d)
for _code, _forms in _INFL_RU.items():
    _INFLECT.setdefault(_code, {})["ru"] = _forms
