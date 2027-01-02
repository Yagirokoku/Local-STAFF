"""Speech choices for TinyASR + Index Translate. UI locales are independent."""
import re
import unicodedata

from .langlock import SUPPORTED as NEMOTRON

# One choice per spoken language. Related languages share a file. The first
# decoder is preferred where several packs contain the same secondary language.
_PACKS = {
    "en-ru-uk": "en ru uk", "en-es-it-pt": "es it pt", "fr-de": "fr de",
    "pl-cs-sk": "pl cs sk", "nl-sv-no-da-is-af": "nl sv no da is af",
    "ro-sq": "ro sq", "hu-fi-et": "hu fi et", "el": "el",
    "bg-sr-hr-bs-sl-mk": "bg sr hr bs sl mk", "be": "be", "lt-lv": "lt lv",
    "hi-mr-ur": "hi mr ur", "bn": "bn", "gu-bn-pa-si-or-as": "gu pa si or as",
    "ta-te-kn-ml": "ta te kn ml", "zh": "zh", "ja": "ja", "yue": "yue", "ko": "ko",
    "ar": "ar", "fa": "fa", "am": "am", "ku": "ku", "he": "he", "id-ms": "id ms",
    "vi": "vi", "th-lo": "th lo", "my": "my", "en-km": "km", "tr-az": "tr az",
    "uz": "uz", "kk-ky": "kk ky", "tg": "tg", "tk": "tk", "mn": "mn",
    "tt-ba": "tt ba", "ka-hy": "ka hy",
}
PACK = {lang: stem + ".tzf" for stem, codes in _PACKS.items() for lang in codes.split()}
DECODER = {"zh": "zh-Hans", "no": "no-Bokmål", "ku": "ku-Kurmanji", "uz": "uz-Latn"}
LANGUAGES = NEMOTRON + tuple(c for c in PACK if c not in NEMOTRON)

# Approximate worldwide L1 + L2 order, limited to supported speech varieties.
# This is a UI default, not a probability table or the staff language list.
CUSTOMER_ORDER = tuple((
    "en zh hi es ar fr bn pt id ur ru de ja mr vi te tr ta "
    "yue fa ko am th it gu kn pl my or uk ml pa ms uz nl ro as "
    "kk si km af ku el sv cs hu tg he az sr bg tk sq sk hr "
    "ky da fi no hy be mn tt lo ka lt bs sl lv mk ba et is"
).split())

def valid_customer_order(order):
    """Only an exact permutation of supported speech codes is a preference."""
    return (isinstance(order, (list, tuple)) and len(order) == len(LANGUAGES)
            and all(isinstance(c, str) and c in PACK for c in order)
            and len(set(order)) == len(LANGUAGES))

# Names supplied to the translator, never guessed from the Windows UI language.
INDEX_NAMES = {
    "as": "Assamese", "ba": "Bashkir", "be": "Belarusian", "hy": "Armenian",
    "ka": "Georgian", "kn": "Kannada", "ku": "Northern Kurdish (Kurmanji)",
    "ky": "Kyrgyz", "or": "Odia", "pa": "Punjabi (Gurmukhi)", "tg": "Tajik",
    "tk": "Turkmen", "tt": "Tatar", "uk": "Ukrainian", "yue": "Cantonese",
    "no": "Norwegian Bokmål", "uz": "Uzbek (Latin)", "sr": "Serbian (Cyrillic)",
}

# Reuse the existing language/column checks for every extra writing system.
SCRIPT_RANGES = {
    "kana": "\u3041-\u3096\u309d-\u30ff\uff66-\uff9d",
    "han": "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff",
    "cyr": "\u0400-\u04ff\u0500-\u052f",
    "lat": "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u0259\u1e00-\u1eff",
    "hang": "\u1100-\u11ff\u3130-\u318f\uac00-\ud7af",
    "thai": "\u0e00-\u0e7f", "lao": "\u0e80-\u0eff",
    "khmr": "\u1780-\u17ff", "mymr": "\u1000-\u109f",
    "deva": "\u0900-\u097f", "beng": "\u0980-\u09ff", "sinh": "\u0d80-\u0dff",
    "arab": "\u0600-\u06ff\u0750-\u077f\ufb50-\ufeff",
    "grek": "\u0370-\u03ff", "hebr": "\u0590-\u05ff",
    "gujr": "\u0a80-\u0aff", "guru": "\u0a00-\u0a7f", "orya": "\u0b00-\u0b7f",
    "taml": "\u0b80-\u0bff", "telu": "\u0c00-\u0c7f", "knda": "\u0c80-\u0cff",
    "mlym": "\u0d00-\u0d7f", "ethi": "\u1200-\u137f",
    "geor": "\u10a0-\u10ff\u1c90-\u1cbf", "armn": "\u0530-\u058f",
}
ALPHABETS = {
    "lat": "en vi pt es fr de pl nl cs it tr sk sv no da is af ro sq hu fi et hr bs sl lt lv ku id ms az uz tk",
    "cyr": "ru uk bg sr mk be kk ky tg mn tt ba", "han": "zh yue", "hang": "ko",
    "arab": "ar ur fa", "deva": "hi mr", "beng": "bn as", "grek": "el", "hebr": "he",
    "thai": "th", "lao": "lo", "mymr": "my", "khmr": "km", "sinh": "si",
    "gujr": "gu", "guru": "pa", "orya": "or", "taml": "ta", "telu": "te",
    "knda": "kn", "mlym": "ml", "ethi": "am", "geor": "ka", "armn": "hy",
}
SCRIPTS = {code: {script} for script, codes in ALPHABETS.items() for code in codes.split()}
SCRIPTS["ja"] = {"kana", "han"}

# The Index retry template uses explicit language and writing system names.
INDEX_RETRY_NAMES = {
    "en": "英语", "ru": "俄语", "uk": "乌克兰语", "es": "西班牙语", "it": "意大利语",
    "pt": "葡萄牙语", "fr": "法语", "de": "德语", "pl": "波兰语", "cs": "捷克语",
    "sk": "斯洛伐克语", "nl": "荷兰语", "sv": "瑞典语", "no": "书面挪威语",
    "da": "丹麦语", "is": "冰岛语", "af": "南非荷兰语", "ro": "罗马尼亚语",
    "sq": "阿尔巴尼亚语", "hu": "匈牙利语", "fi": "芬兰语", "et": "爱沙尼亚语",
    "el": "希腊语", "bg": "保加利亚语", "sr": "塞尔维亚语（西里尔字母）",
    "hr": "克罗地亚语", "bs": "波斯尼亚语", "sl": "斯洛文尼亚语", "mk": "马其顿语",
    "be": "白俄罗斯语", "lt": "立陶宛语", "lv": "拉脱维亚语", "hi": "印地语",
    "mr": "马拉地语", "ur": "乌尔都语", "bn": "孟加拉语", "gu": "古吉拉特语",
    "pa": "旁遮普语（古木基文）", "si": "僧伽罗语", "or": "奥里亚语",
    "as": "阿萨姆语", "ta": "泰米尔语", "te": "泰卢固语", "kn": "卡纳达语",
    "ml": "马拉雅拉姆语", "zh": "中文", "ja": "日语", "yue": "粤语", "ko": "韩语",
    "ar": "阿拉伯语", "fa": "波斯语", "am": "阿姆哈拉语",
    "ku": "北库尔德语（库尔曼吉语，拉丁字母）", "he": "希伯来语", "id": "印尼语",
    "ms": "马来语", "vi": "越南语", "th": "泰语", "lo": "老挝语", "my": "缅甸语",
    "km": "高棉语", "tr": "土耳其语", "az": "阿塞拜疆语",
    "uz": "乌兹别克语（拉丁字母）", "kk": "哈萨克语", "ky": "吉尔吉斯语",
    "tg": "塔吉克语", "tk": "土库曼语", "mn": "蒙古语（西里尔字母）", "tt": "鞑靼语",
    "ba": "巴什基尔语", "ka": "格鲁吉亚语", "hy": "亚美尼亚语",
}

# Preserve the existing checks for the original 17 choices. All additional
# decoders have exactly one configured writing system.
EXTENDED = frozenset(PACK).difference(NEMOTRON)
TARGET_SCRIPT = {code: re.compile("[" + SCRIPT_RANGES[next(iter(SCRIPTS[code]))] + "]")
                 for code in EXTENDED}
_LATIN = re.compile("[" + SCRIPT_RANGES["lat"] + "]")

def mixed_script(source, result, target):
    """Detect invented cross-script letters while allowing names and numbers."""
    pattern = TARGET_SCRIPT.get(target)
    if not pattern or not result:
        return False
    letters = unicodedata.normalize("NFKC", result)
    # Latin product names can appear in any language. Also allow a name
    # carried over verbatim beside a translation in the target script.
    extra = [c for c in letters if c.isalpha() and c not in "ー々ʻʼ"
             and not pattern.match(c) and not _LATIN.match(c)]
    if not extra:
        return False
    return not pattern.search(letters) or any(c not in (source or "") for c in extra)
