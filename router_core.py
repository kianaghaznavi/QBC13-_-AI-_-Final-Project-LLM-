"""router_core.py - Router + Query Understanding for the Digikala shopping assistant (QBC13 final project).

route(query, mode) -> RouteResult
    intent            : search | qa | compare | analytics | out_of_scope | clarify
    filters           : category_text, brand_text, min/max price (TOMAN), price_sensitivity, satisfaction_level,
                        min_rating (0-5), min_recommend_ratio (0-1)
    resolved          : category / brand matched against the real dataset names (+ candidates)
    data_filters      : the same constraints converted to the dataset's units (price unit, rating scale)
    warnings, meta    : validation flags, model(s) used, latency, tokens, cache hits, ...

Design decisions (all explainable in the report):
  * The LLM never invents numbers: explicit numbers are parsed by deterministic rules; vague wishes
    ("not too expensive", "buyers are satisfied") become price_sensitivity / satisfaction_level.
  * The UI `mode` (buyer / manager) restricts the allowed intents; the number of selected products is a hint.
  * Optional cascade: cheap model first, strong model only when the cheap one is unsure / invalid.
"""
import hashlib
import json
import math
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, field_validator

# =====================================================================
# 0) Constants
# =====================================================================
INTENTS = ["search", "qa", "compare", "analytics", "out_of_scope", "clarify"]
ANALYTICS_TYPES = ["top_complaints", "dissatisfaction_features", "high_reviews_low_recommend", "brand_comparison", "other"]
ALLOWED_BY_MODE = {
    "buyer": ["search", "qa", "compare", "out_of_scope", "clarify"],
    "manager": ["analytics", "out_of_scope", "clarify"],
    None: list(INTENTS),
}
DEFAULT_CLARIFY_Q = "منظورت دقیقاً چیه؟ لطفاً بگو دنبال چه محصولی یا کدام محصول/دسته هستی."
MODE_VIOLATION_Q = "این سؤال با بخش فعلی (خریدار/مدیر) سازگار نیست. لطفاً سؤالت را دوباره بیان کن یا بخش دیگری را انتخاب کن."

# =====================================================================
# 1) Text normalisation
# =====================================================================
_CHAR_MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا"})
_DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_DIACRITICS = re.compile("[\u064b-\u065f\u0670\u0640]")
_INVISIBLE = re.compile("[\u200b\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_SPACES = re.compile(r"\s+")


def normalize_query(q: Any) -> str:
    """NFKC, Arabic->Persian letters, digits->ASCII, no diacritics, ZWNJ->space, single spaces."""
    if q is None:
        return ""
    s = unicodedata.normalize("NFKC", str(q))
    s = s.translate(_CHAR_MAP).translate(_DIGIT_MAP)
    s = _DIACRITICS.sub("", s)
    s = s.replace("\u200c", " ")
    s = _INVISIBLE.sub("", s)
    s = re.sub(r"(?<=\d)[,\u066c](?=\d{3}(?!\d))", "", s)      # thousands separators: 500,000 -> 500000
    s = re.sub(r"(?<=\d)[/\u066b](?=\d)", ".", s)              # decimal separator: 2/5 -> 2.5
    return _SPACES.sub(" ", s).strip()


def has_numeric_mention(q: str) -> bool:
    """True if the (normalised) query contains a digit or a Persian number word."""
    t = normalize_query(q)
    if re.search(r"\d", t):
        return True
    toks = set(re.findall(r"[^\W\d_]+", t))
    return bool(toks & (set(_NUM_WORDS) - {"نه", "ده", "سی", "صد"})) or bool(toks & set(_MULT)) or "درصد" in toks


# =====================================================================
# 2) Rule-based price parser (explicit numbers only; output in TOMAN)
# =====================================================================
_NUM_WORDS = {
    "صفر": 0, "یک": 1, "یه": 1, "دو": 2, "سه": 3, "چهار": 4, "پنج": 5, "شش": 6, "شیش": 6, "هفت": 7, "هشت": 8, "نه": 9,
    "ده": 10, "یازده": 11, "دوازده": 12, "سیزده": 13, "چهارده": 14, "پانزده": 15, "پونزده": 15, "شانزده": 16,
    "شونزده": 16, "هفده": 17, "هجده": 18, "نوزده": 19, "بیست": 20, "سی": 30, "چهل": 40, "پنجاه": 50, "شصت": 60,
    "هفتاد": 70, "هشتاد": 80, "نود": 90, "صد": 100, "یکصد": 100, "دویست": 200, "سیصد": 300, "چهارصد": 400,
    "پانصد": 500, "پونصد": 500, "ششصد": 600, "هفتصد": 700, "هشتصد": 800, "نهصد": 900, "نیم": 0.5,
}
_MULT = {"هزار": 1_000, "میلیون": 1_000_000, "ملیون": 1_000_000, "میلیارد": 1_000_000_000}
_CURRENCY = {"تومان", "تومن", "تومانی", "تومنی", "تومنه", "تومانه", "ریال", "ریالی"}
_UPPER = {"زیر", "کمتر", "حداکثر", "حدکثر", "نهایتا", "سقف", "ماکسیمم", "پایینتر"}
_LOWER = {"بالای", "بیشتر", "حداقل", "حدقل", "بیش", "مینیمم"}
_APPROX = {"حدود", "حدودا", "نزدیک", "تقریبا", "حوالی", "حدودی"}
_BUDGET = {"بودجه", "بودجم", "بودجمه"}
_NON_PRICE_UNITS = {
    "mah", "میلی", "وات", "گیگ", "گیگابایت", "ترابایت", "مگ", "مگابایت", "مگاپیکسل", "اینچ", "درصد", "سانت", "سانتی",
    "متر", "کیلو", "کیلوگرم", "گرم", "لیتر", "میلیلیتر", "ولت", "هرتز", "rpm", "دور", "ساله", "سال", "ماه", "روز",
    "نفره", "تایی", "عددی", "جلدی", "برگ", "ساعت", "دقیقه", "kg", "gb", "tb", "mp", "cm", "mm", "w", "v", "hz", "نفر",
}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", text)


def _num_at(tokens: List[str], i: int) -> Optional[float]:
    if i >= len(tokens):
        return None
    t = tokens[i]
    if t[0].isdigit():
        return float(t)
    if t in _NUM_WORDS:
        return float(_NUM_WORDS[t])
    return None


def _compound(tokens: List[str], i: int) -> Tuple[float, int]:
    """number [و number]*  (e.g. 'بیست و پنج', 'دو و نیم', '2 و نیم'). returns (value, next_index)."""
    val = _num_at(tokens, i)
    j = i + 1
    while j + 1 < len(tokens) and tokens[j] == "و" and _num_at(tokens, j + 1) is not None:
        nxt = _num_at(tokens, j + 1)
        # digits must not be glued by "و" (e.g. "2 و 3" is a range-like phrase, not 5) - only words/"نیم" may be added
        if tokens[j + 1][0].isdigit():
            break
        val += nxt
        j += 2
    return val, j


def _parse_amount(tokens: List[str], i: int) -> Optional[Dict[str, Any]]:
    n = len(tokens)
    if _num_at(tokens, i) is None:
        return None
    raw, j = _compound(tokens, i)
    mult = None
    amount = raw
    if j < n and tokens[j] in _MULT:
        mult = _MULT[tokens[j]]
        amount = raw * mult
        j += 1
        if j + 1 < n and tokens[j] == "و" and tokens[j + 1] == "نیم":                      # "1 میلیون و نیم" = 1.5 million
            amount += 0.5 * mult
            j += 2
        elif j + 1 < n and tokens[j] == "و" and _num_at(tokens, j + 1) is not None:     # "2 میلیون و 500 (هزار)"
            r_val, k = _compound(tokens, j + 1)
            if k < n and tokens[k] in _MULT and _MULT[tokens[k]] < mult:
                amount += r_val * _MULT[tokens[k]]
                j = k + 1
            elif r_val < 1000 and mult >= 1_000_000:
                amount += r_val * 1000
                j = k
    currency = None
    if j < n and tokens[j] in _CURRENCY:
        currency = tokens[j]
        j += 1
    return {"value": amount, "raw": raw, "mult": mult, "currency": currency, "start": i, "end": j,
            "is_word": not tokens[i][0].isdigit()}


def _is_price_like(a: Dict[str, Any], tokens: List[str]) -> bool:
    if a["mult"] is not None or a["currency"] is not None:
        return True
    if a["is_word"]:
        return False
    nxt = tokens[a["end"]].lower() if a["end"] < len(tokens) else ""
    if nxt in _NON_PRICE_UNITS:
        return False
    return a["value"] >= 10_000


def _to_toman(a: Dict[str, Any]) -> float:
    return a["value"] / 10.0 if a["currency"] in ("ریال", "ریالی") else a["value"]


@dataclass
class PriceParse:
    min_price: Optional[int] = None
    max_price: Optional[int] = None
    found_amount: bool = False       # an explicit price-like number exists in the query
    cue_resolved: bool = False       # ... and we understood whether it is a min / max / range / approx


def parse_price_constraints(query: str) -> PriceParse:
    text = normalize_query(query)
    tokens = _tokenize(text)
    n = len(tokens)
    out = PriceParse()
    lo: Optional[float] = None
    hi: Optional[float] = None
    i = 0
    while i < n:
        a = _parse_amount(tokens, i)
        if a is None:
            i += 1
            continue
        end = a["end"]
        # ---------- range:  X تا Y   |   بین X و Y   |   از X تا Y
        is_range_sep = end < n and (tokens[end] in ("تا", "الی") or (tokens[end] == "و" and "بین" in tokens[max(0, i - 2):i]))
        if is_range_sep and _num_at(tokens, end + 1) is not None:
            b = _parse_amount(tokens, end + 1)
            if b is not None:
                if a["mult"] is None and b["mult"] is not None and not a["currency"]:
                    a = dict(a, value=a["raw"] * b["mult"])
                elif b["mult"] is None and a["mult"] is not None and not b["currency"] and b["raw"] < 1000:
                    b = dict(b, value=b["raw"] * a["mult"])
                v1, v2 = _to_toman(a), _to_toman(b)
                if min(v1, v2) >= 1000 and (a["mult"] or b["mult"] or a["currency"] or b["currency"] or min(v1, v2) >= 10_000):
                    out.found_amount = out.cue_resolved = True
                    lo = min(v1, v2) if lo is None else lo
                    hi = max(v1, v2) if hi is None else hi
                    i = b["end"]
                    continue
        if not _is_price_like(a, tokens):
            i = max(a["end"], i + 1)
            continue
        v = _to_toman(a)
        out.found_amount = True
        before = tokens[max(0, i - 3):i]
        after = tokens[end:end + 3]
        cue = None
        for t in reversed(before):                       # nearest cue wins
            if t in _APPROX:
                cue = "approx"; break
            if t in _UPPER or t in _BUDGET:
                cue = "upper"; break
            if t in _LOWER:
                cue = "lower"; break
        if cue is None and before and before[-1] == "تا" and (len(before) < 2 or _num_at(tokens, i - 2) is None):
            cue = "upper"
        if cue is None:
            for k, t in enumerate(after):
                if t in _UPPER:
                    cue = "upper"; break
                if t in _LOWER:
                    cue = "lower"; break
                if t == "به" and k + 1 < len(after) and after[k + 1] in ("بالا", "بالاتر"):
                    cue = "lower"; break
                if t == "به" and k + 1 < len(after) and after[k + 1] in ("پایین", "پایینتر"):
                    cue = "upper"; break
                if t in ("بالاتر",):
                    cue = "lower"; break
        if cue == "upper":
            hi = v if hi is None else min(hi, v); out.cue_resolved = True
        elif cue == "lower":
            lo = v if lo is None else max(lo, v); out.cue_resolved = True
        elif cue == "approx":
            lo = 0.8 * v if lo is None else lo
            hi = 1.2 * v if hi is None else hi
            out.cue_resolved = True
        i = max(end, i + 1)
    out.min_price = int(round(lo)) if lo is not None else None
    out.max_price = int(round(hi)) if hi is not None else None
    return out


# =====================================================================
# 3) Schemas
# =====================================================================
def _to_float(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if not (isinstance(v, float) and math.isnan(v)) else None
    s = str(v).strip().translate(_DIGIT_MAP).replace(",", "").replace("\u066c", "").replace("\u066b", ".")
    if s.lower() in ("", "null", "none", "nan", "n/a", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


class Filters(BaseModel):
    category_text: Optional[str] = None           # what the user said about the product type (free text)
    brand_text: Optional[str] = None
    min_price: Optional[int] = None              # TOMAN, explicit numbers only
    max_price: Optional[int] = None
    price_sensitivity: Optional[Literal["low", "medium", "high"]] = None     # high = wants cheap
    satisfaction_level: Optional[Literal["medium", "high"]] = None           # vague "users should be satisfied"
    min_rating: Optional[float] = None          # 0-5 scale, explicit numbers only
    min_recommend_ratio: Optional[float] = None  # 0-1, explicit numbers only

    @field_validator("category_text", "brand_text", mode="before")
    @classmethod
    def _txt(cls, v):
        if v is None:
            return None
        s = str(v).strip()
        return None if s.lower() in ("", "null", "none", "n/a") else s

    @field_validator("min_price", "max_price", mode="before")
    @classmethod
    def _price(cls, v):
        f = _to_float(v)
        return None if f is None or f < 0 else int(round(f))

    @field_validator("min_rating", "min_recommend_ratio", mode="before")
    @classmethod
    def _num(cls, v):
        return _to_float(v)

    @field_validator("price_sensitivity", "satisfaction_level", mode="before")
    @classmethod
    def _enum(cls, v):
        if v is None:
            return None
        s = str(v).strip().lower()
        return None if s in ("", "null", "none", "n/a") else s


class LLMRoute(BaseModel):
    """What the LLM must return."""
    intent: Literal["search", "qa", "compare", "analytics", "out_of_scope", "clarify"]
    analytics_type: Optional[Literal["top_complaints", "dissatisfaction_features", "high_reviews_low_recommend",
                                     "brand_comparison", "other"]] = None
    filters: Filters = Field(default_factory=Filters)
    semantic_query: Optional[str] = None
    product_mentions: List[str] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    confidence: float = 0.5

    @field_validator("intent", mode="before")
    @classmethod
    def _intent(cls, v):
        return str(v).strip().lower().replace("-", "_").replace(" ", "_")

    @field_validator("analytics_type", mode="before")
    @classmethod
    def _at(cls, v):
        if v is None:
            return None
        s = str(v).strip().lower()
        return None if s in ("", "null", "none") else s

    @field_validator("filters", mode="before")
    @classmethod
    def _filters(cls, v):
        return {} if v is None else v

    @field_validator("semantic_query", "clarification_question", mode="before")
    @classmethod
    def _opt_txt(cls, v):
        if v is None:
            return None
        s = str(v).strip()
        return None if s.lower() in ("", "null", "none") else s

    @field_validator("product_mentions", mode="before")
    @classmethod
    def _mentions(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return [str(x).strip() for x in v if str(x).strip()]

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v):
        f = _to_float(v)
        if f is None:
            return 0.5
        if f > 1.0 and f <= 100.0:      # model answered in percent
            f = f / 100.0
        return max(0.0, min(1.0, f))


class RouteResult(BaseModel):
    query: str
    mode: Optional[str] = None
    intent: str
    analytics_type: Optional[str] = None
    filters: Filters = Field(default_factory=Filters)
    semantic_query: Optional[str] = None
    product_mentions: List[str] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    confidence: float = 0.0
    resolved: Dict[str, Any] = Field(default_factory=dict)
    data_filters: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    meta: Dict[str, Any] = Field(default_factory=dict)


def extract_json(text: str) -> Any:
    """Parse the first JSON object in `text` (handles ```json fences and surrounding prose)."""
    if text is None:
        raise ValueError("empty response")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for k in range(start, len(t)):
        c = t[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:k + 1])
    raise ValueError("unbalanced JSON object")


# =====================================================================
# 4) Prompt + few-shot (few-shot queries MUST stay disjoint from the evaluation set)
# =====================================================================
FEWSHOT: List[Dict[str, Any]] = [
    {"q": "یه ماگ حرارتی با کیفیت و مقرون به صرفه پیشنهاد بده", "mode": "buyer", "n": 0,
     "out": {"intent": "search", "filters": {"category_text": "ماگ حرارتی", "price_sensitivity": "high", "satisfaction_level": "high"},
             "semantic_query": "ماگ حرارتی", "confidence": 0.95}},
    {"q": "ست لوازم آشپزخانه تفلون زیر ۸۰۰ هزار تومن", "mode": "buyer", "n": 0,
     "out": {"intent": "search", "filters": {"category_text": "ست لوازم آشپزخانه تفلون", "max_price": 800000},
             "semantic_query": "ست لوازم آشپزخانه تفلون", "confidence": 0.96}},
    {"q": "بهترین مودم وای فای از برند تی پی لینک که حداقل ۴.۵ امتیاز داشته باشه", "mode": "buyer", "n": 0,
     "out": {"intent": "search", "filters": {"category_text": "مودم وای فای", "brand_text": "تی پی لینک", "min_rating": 4.5},
             "semantic_query": "مودم وای فای", "confidence": 0.95}},
    {"q": "مشابه همین محصول ولی ارزون تر پیشنهاد بده", "mode": "buyer", "n": 1,
     "out": {"intent": "search", "filters": {"price_sensitivity": "high"}, "semantic_query": "محصول مشابه با قیمت کمتر", "confidence": 0.85}},
    {"q": "از نظر خریدارها این محصول تو مصرف روزانه خوب دوام میاره؟", "mode": "buyer", "n": 1,
     "out": {"intent": "qa", "semantic_query": "دوام در مصرف روزانه", "confidence": 0.95}},
    {"q": "نظرات کاربران درباره‌ی دوربین کانن EOS 250D چیه؟", "mode": "buyer", "n": 0,
     "out": {"intent": "qa", "semantic_query": "نظرات کاربران", "product_mentions": ["کانن EOS 250D"], "confidence": 0.93}},
    {"q": "ایرادهاش چیه؟", "mode": "buyer", "n": 1,
     "out": {"intent": "qa", "semantic_query": "ایرادهای محصول", "confidence": 0.9}},
    {"q": "از بین این دو تا، رضایت خریدارها از کدوم بیشتره؟", "mode": "buyer", "n": 2,
     "out": {"intent": "compare", "semantic_query": "رضایت خریداران", "confidence": 0.95}},
    {"q": "مک بوک ایر M2 در برابر لنوو یوگا؛ کدوم از نظر باتری بهتره؟", "mode": "buyer", "n": 0,
     "out": {"intent": "compare", "semantic_query": "عمر باتری", "product_mentions": ["مک بوک ایر M2", "لنوو یوگا"], "confidence": 0.94}},
    {"q": "شکایت‌های رایج مشتریان در دسته‌ی اسباب‌بازی چیه؟", "mode": "manager", "n": 0,
     "out": {"intent": "analytics", "analytics_type": "top_complaints", "filters": {"category_text": "اسباب بازی"},
             "semantic_query": "شکایت‌های رایج", "confidence": 0.96}},
    {"q": "برندهای پرفروش دسته‌ی کتانی رو از نظر رضایت مشتری مقایسه کن", "mode": "manager", "n": 0,
     "out": {"intent": "analytics", "analytics_type": "brand_comparison", "filters": {"category_text": "کتانی"},
             "semantic_query": "مقایسه رضایت برندها", "confidence": 0.93}},
    {"q": "محصولات دسته‌ی ماسک صورت که نظر زیاد دارن ولی کمتر پیشنهاد می‌شن", "mode": "manager", "n": 0,
     "out": {"intent": "analytics", "analytics_type": "high_reviews_low_recommend", "filters": {"category_text": "ماسک صورت"},
             "semantic_query": "نظر زیاد و درصد پیشنهاد پایین", "confidence": 0.94}},
    {"q": "قیمت دلار امروز چنده؟", "mode": None, "n": 0,
     "out": {"intent": "out_of_scope", "confidence": 0.97}},
    {"q": "پیگیری مرسوله‌م رو برام انجام بده", "mode": "buyer", "n": 0,
     "out": {"intent": "out_of_scope", "confidence": 0.9}},
    {"q": "یکی خوب بهم معرفی کن", "mode": None, "n": 0,
     "out": {"intent": "clarify", "clarification_question": "دنبال چه نوع محصولی هستی و بودجه‌ات تقریباً چقدره؟", "confidence": 0.9}},
    {"q": "کدومش بهتره؟", "mode": None, "n": 0,
     "out": {"intent": "clarify", "clarification_question": "منظورت کدام محصولات است؟ لطفاً نام یا دو محصول را مشخص کن.", "confidence": 0.92}},
]

SYSTEM_PROMPT = """You are the ROUTER + QUERY-UNDERSTANDING module of a Persian-language online shopping assistant built on real product data and real customer reviews.
Read the user's message and return ONE JSON object (no prose, no markdown) saying which module must handle it and which constraints it contains.

INTENTS
- search: a buyer describes a need and wants product suggestions (product type, price, brand, how satisfied other buyers are...).
- qa: a question about the real reviews/experience of ONE specific product (the product selected in the UI, or named in the message): satisfaction, defects, quality, durability, "is it worth buying?".
- compare: the user wants two or more specific products compared (products selected in the UI, or named in the message).
- analytics: a store/category MANAGER asks about a whole category, brand or set of products: most frequent complaints, disliked features, products with many reviews but a low recommendation rate, differences between brands.
- out_of_scope: not about products/reviews (weather, news, code, chit-chat, order tracking, returns policy, ...).
- clarify: too vague to route, or it never says what/which product or category it is about (e.g. "which one is better?" when no products are selected or named; "recommend something good" with no product type).

ROUTING RULES
1. Use `allowed_intents` from the input: choose only from it. If the message clearly needs a different intent, use "clarify".
2. `selected_product_count` is the number of products selected in the UI. 1 selected + a question about reviews -> qa. 2+ selected + "which is better" -> compare. 0 selected and no product named + "which is better?" -> clarify.
3. If the intent is clear but a product is missing (e.g. "compare them" with nothing selected) keep the clear intent; do not use clarify for that.
4. analytics_type (only for analytics): top_complaints | dissatisfaction_features | high_reviews_low_recommend | brand_comparison | other.

FILTER RULES (never invent values)
- category_text / brand_text: copy what the user said (Persian), without price or rating words.
- min_price / max_price: TOMAN integers, ONLY if the user states an explicit number ("زیر ۵۰۰ هزار تومان" -> max_price 500000; "بین ۸ تا ۱۲ میلیون" -> 8000000 and 12000000; "حدود ۲ میلیون" -> 1600000 and 2400000). Never convert vague words into numbers.
- price_sensitivity: "high" when the user wants it cheap/affordable ("گرون نباشه", "ارزون", "مقرون به صرفه"), "low" when price does not matter or they want premium, otherwise null.
- satisfaction_level: "high" when they want products that buyers are happy with ("خریدارها راضی باشن", "نظر خوب"), "medium" for a mild wish, otherwise null.
- min_rating: only for an explicit rating number, on a 0-5 scale. min_recommend_ratio: only for an explicit percentage, as a 0-1 fraction ("بیش از ۸۰ درصد پیشنهاد" -> 0.8).
- Everything not mentioned must be null.
- semantic_query: a short Persian phrase describing the need or topic, without prices/ratings.
- product_mentions: product names written in the message (empty list if none).
- clarification_question: Persian, one short question, ONLY when intent is "clarify".
- confidence: 0.0-1.0, how sure you are about the intent.

OUTPUT JSON SCHEMA (all keys required):
{"intent": "...", "analytics_type": null, "filters": {"category_text": null, "brand_text": null, "min_price": null, "max_price": null, "price_sensitivity": null, "satisfaction_level": null, "min_rating": null, "min_recommend_ratio": null}, "semantic_query": null, "product_mentions": [], "clarification_question": null, "confidence": 0.9}
"""


def _full_out(out: Dict[str, Any]) -> Dict[str, Any]:
    base = {"intent": None, "analytics_type": None,
            "filters": {k: None for k in ["category_text", "brand_text", "min_price", "max_price", "price_sensitivity",
                                           "satisfaction_level", "min_rating", "min_recommend_ratio"]},
            "semantic_query": None, "product_mentions": [], "clarification_question": None, "confidence": 0.9}
    base.update({k: v for k, v in out.items() if k != "filters"})
    base["filters"].update(out.get("filters", {}))
    return base


def user_payload(query: str, mode: Optional[str], n_selected: int) -> str:
    return json.dumps({"mode": mode or "unknown", "allowed_intents": ALLOWED_BY_MODE.get(mode, INTENTS),
                       "selected_product_count": int(n_selected), "query": query}, ensure_ascii=False)


def build_system_prompt(fewshot: Optional[List[Dict[str, Any]]] = None) -> str:
    fewshot = FEWSHOT if fewshot is None else fewshot
    lines = [SYSTEM_PROMPT, "EXAMPLES (input -> output):"]
    for ex in fewshot:
        lines.append("INPUT: " + user_payload(ex["q"], ex["mode"], ex["n"]))
        lines.append("OUTPUT: " + json.dumps(_full_out(ex["out"]), ensure_ascii=False))
    return "\n".join(lines)


# =====================================================================
# 5) LLM client (OpenAI-compatible): retries, parameter adaptation, disk cache, call log
# =====================================================================
class CallLogger:
    def __init__(self):
        self.rows: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, row: Dict[str, Any]):
        with self._lock:
            self.rows.append(row)

    def to_frame(self):
        import pandas as pd
        return pd.DataFrame(self.rows)

    def reset(self):
        with self._lock:
            self.rows = []


class LLMClient:
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None, verify_ssl: bool = True,
                 timeout: float = 60.0, max_retries: int = 3, cache_path: Optional[str] = None,
                 logger: Optional[CallLogger] = None, client: Any = None, is_fake: bool = False):
        self.is_fake = is_fake
        self.max_retries = max_retries
        self.logger = logger or CallLogger()
        self._lock = threading.Lock()
        self._params: Dict[str, Dict[str, Any]] = {}
        if client is not None:
            self.client = client
        else:
            import httpx
            from openai import OpenAI
            self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0,
                                 http_client=httpx.Client(verify=verify_ssl, timeout=timeout))
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    self._cache[r["key"]] = r
                except Exception:
                    continue

    # ---- helpers
    @staticmethod
    def _key(model, messages, temperature, json_mode) -> str:
        blob = json.dumps({"m": model, "msgs": messages, "t": temperature, "j": json_mode}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _is_retriable(e: Exception) -> bool:
        status = getattr(e, "status_code", None)
        name = type(e).__name__.lower()
        if status in (408, 409, 425, 429, 500, 502, 503, 504):
            return True
        return any(k in name for k in ("timeout", "connection", "ratelimit", "internalserver"))

    def list_models(self) -> List[str]:
        return sorted(m.id for m in self.client.models.list().data)

    # ---- main entry
    def chat(self, model: str, system: str, user: str, temperature: float = 0.0, max_tokens: int = 500,
             json_mode: bool = True, stage: str = "") -> Dict[str, Any]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        key = self._key(model, messages, temperature, json_mode)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            row = {"model": model, "stage": stage, "cache_hit": True, "ok": True, "latency_s": 0.0,
                   "latency_orig_s": hit.get("latency_s", 0.0), "prompt_tokens": hit.get("prompt_tokens"),
                   "completion_tokens": hit.get("completion_tokens"), "error": None, "attempts": 0}
            self.logger.add(row)
            return {"text": hit["text"], **{k: row[k] for k in ("prompt_tokens", "completion_tokens", "latency_s", "latency_orig_s", "cache_hit")}}

        with self._lock:
            params = self._params.setdefault(model, {"temperature": True, "tok_key": "max_tokens", "json": json_mode})
        attempts, adapts, t_start = 0, 0, time.time()
        cur_max = max_tokens
        last_err = None
        while True:
            kwargs: Dict[str, Any] = dict(model=model, messages=messages)
            if params["temperature"]:
                kwargs["temperature"] = temperature
            kwargs[params["tok_key"]] = cur_max
            if params["json"] and json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                lat = time.time() - t0
                choice = resp.choices[0]
                text = (choice.message.content or "").strip()
                finish = getattr(choice, "finish_reason", None)
                if not text and finish == "length" and cur_max < 4000 and adapts < 6:     # reasoning models can eat the budget
                    cur_max *= 3
                    adapts += 1
                    continue
                usage = getattr(resp, "usage", None)
                pt = getattr(usage, "prompt_tokens", None) if usage else None
                ct = getattr(usage, "completion_tokens", None) if usage else None
                total_lat = time.time() - t_start
                row = {"model": model, "stage": stage, "cache_hit": False, "ok": bool(text), "latency_s": total_lat,
                       "latency_orig_s": total_lat, "prompt_tokens": pt, "completion_tokens": ct, "error": None,
                       "attempts": attempts + 1}
                self.logger.add(row)
                if text and self.cache_path is not None:
                    rec = {"key": key, "model": model, "text": text, "prompt_tokens": pt, "completion_tokens": ct, "latency_s": total_lat}
                    with self._lock:
                        self._cache[key] = rec
                        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(self.cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return {"text": text, "prompt_tokens": pt, "completion_tokens": ct, "latency_s": total_lat,
                        "latency_orig_s": total_lat, "cache_hit": False}
            except Exception as e:                                                       # noqa: BLE001
                last_err = e
                msg = str(e).lower()
                status = getattr(e, "status_code", None)
                if status == 400 or "bad request" in type(e).__name__.lower() or "unsupported" in msg:
                    changed = False
                    if params["temperature"] and "temperature" in msg:
                        params["temperature"] = False; changed = True
                    elif params["tok_key"] == "max_tokens" and ("max_completion_tokens" in msg or "max_tokens" in msg):
                        params["tok_key"] = "max_completion_tokens"; changed = True
                    elif params["json"] and ("response_format" in msg or "json" in msg):
                        params["json"] = False; changed = True
                    if changed and adapts < 6:
                        adapts += 1
                        continue
                if self._is_retriable(e) and attempts < self.max_retries:
                    time.sleep(min(20.0, 1.5 * (2 ** attempts)))
                    attempts += 1
                    continue
                self.logger.add({"model": model, "stage": stage, "cache_hit": False, "ok": False,
                                 "latency_s": time.time() - t_start, "latency_orig_s": time.time() - t_start,
                                 "prompt_tokens": None, "completion_tokens": None, "error": f"{type(e).__name__}: {str(e)[:200]}",
                                 "attempts": attempts + 1})
                raise


# =====================================================================
# 6) Name resolver (category / brand text -> real dataset names)
# =====================================================================
class NameResolver:
    def __init__(self, names: Sequence[str], min_score: float = 0.35):
        from sklearn.feature_extraction.text import TfidfVectorizer
        seen, clean = set(), []
        for x in names:
            if x is None or (isinstance(x, float) and math.isnan(x)):
                continue
            s = str(x).strip()
            if s and s.lower() not in ("none", "nan") and s not in seen:
                seen.add(s)
                clean.append(s)
        self.names = clean
        self.min_score = min_score
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), preprocessor=lambda s: normalize_query(s).lower(), sublinear_tf=True)
        self.X = self.vec.fit_transform(self.names) if self.names else None
        self._exact = {normalize_query(s).lower(): s for s in self.names}

    def resolve(self, text: Optional[str], topk: int = 3) -> Dict[str, Any]:
        if not text or self.X is None:
            return {"best": None, "score": 0.0, "candidates": []}
        t = normalize_query(text).lower()
        if t in self._exact:
            return {"best": self._exact[t], "score": 1.0, "candidates": [(self._exact[t], 1.0)]}
        q = self.vec.transform([text])
        sims = (self.X @ q.T).toarray().ravel()
        order = sims.argsort()[::-1][:topk]
        cands = [(self.names[i], round(float(sims[i]), 4)) for i in order if sims[i] > 0]
        best, score = (cands[0] if cands else (None, 0.0))
        return {"best": best if score >= self.min_score else None, "score": score, "candidates": cands}


# =====================================================================
# 7) Router
# =====================================================================
@dataclass
class RouterConfig:
    primary_model: str = "openai/gpt-4.1-mini"
    strong_model: Optional[str] = None
    strategy: str = "single"                 # "single" | "cascade" | "strong_only"
    conf_threshold: float = 0.70             # cascade: escalate below this confidence
    clarify_below: float = 0.0               # if final confidence < this -> clarify (0 = disabled)
    temperature: float = 0.0
    max_tokens: int = 500
    json_mode: bool = True
    max_parse_retries: int = 1
    price_unit_in_data: str = "toman"        # unit of the dataset's Price column: "toman" | "rial"
    rating_scale_in_data: float = 100.0      # scale of the dataset's product Rate column (0-5 user scale -> x20 for 100)
    category_min_score: float = 0.35
    max_query_chars: int = 1000


class Router:
    def __init__(self, llm: LLMClient, cfg: RouterConfig, categories: Optional[Sequence[str]] = None,
                 brands: Optional[Sequence[str]] = None, fewshot: Optional[List[Dict[str, Any]]] = None):
        self.llm, self.cfg = llm, cfg
        self.system_prompt = build_system_prompt(fewshot)
        self.cat_resolver = NameResolver(categories, cfg.category_min_score) if categories is not None and len(categories) else None
        self.brand_resolver = NameResolver(brands, cfg.category_min_score) if brands is not None and len(brands) else None

    # ---------------------------------------------------------------- one LLM stage
    def _stage(self, model: str, query: str, mode: Optional[str], n_sel: int, stage: str):
        user = user_payload(query, mode, n_sel)
        err_note, parsed, raw, calls = None, None, None, []
        for attempt in range(self.cfg.max_parse_retries + 1):
            u = user if err_note is None else user + "\n\nYour previous output was invalid (" + err_note[:200] + "). Return ONLY a valid JSON object that follows the schema."
            try:
                r = self.llm.chat(model, self.system_prompt, u, self.cfg.temperature, self.cfg.max_tokens, self.cfg.json_mode, stage=stage)
            except Exception as e:                                                      # noqa: BLE001
                return None, calls, f"api_error:{type(e).__name__}"
            calls.append(r)
            raw = r["text"]
            try:
                parsed = LLMRoute.model_validate(extract_json(raw))
                return parsed, calls, None
            except Exception as e:                                                      # noqa: BLE001
                err_note = f"{type(e).__name__}: {e}"
        return None, calls, "invalid_json"

    # ---------------------------------------------------------------- public API
    def route(self, query: str, mode: Optional[str] = None, selected_product_ids: Optional[Sequence[Any]] = None) -> RouteResult:
        t_all = time.time()
        if mode not in ("buyer", "manager"):
            mode = None
        n_sel = len(selected_product_ids) if selected_product_ids else 0
        q_norm = normalize_query(query)[: self.cfg.max_query_chars]
        res = RouteResult(query=str(query), mode=mode, intent="clarify", confidence=0.0)
        meta = {"stages": [], "escalated": False, "fake_llm": bool(self.llm.is_fake), "selected_product_count": n_sel}

        if not q_norm:
            res.clarification_question = DEFAULT_CLARIFY_Q
            res.warnings.append("empty_query")
            meta["latency_s"] = 0.0
            res.meta = self._finish_meta(meta, None)
            return res

        strategy = self.cfg.strategy
        if strategy in ("cascade", "strong_only") and not self.cfg.strong_model:
            raise ValueError("strategy needs RouterConfig.strong_model")
        first_model = self.cfg.strong_model if strategy == "strong_only" else self.cfg.primary_model
        plan = [(first_model, "primary" if strategy != "strong_only" else "strong")]
        if strategy == "cascade":
            plan.append((self.cfg.strong_model, "strong"))

        allowed = ALLOWED_BY_MODE[mode]
        final: Optional[LLMRoute] = None
        raw_first: Optional[LLMRoute] = None
        used_model = None
        reasons: List[str] = []
        for idx, (model, stage) in enumerate(plan):
            parsed, calls, err = self._stage(model, q_norm, mode, n_sel, stage)
            meta["stages"].append({"stage": stage, "model": model, "ok": parsed is not None, "error": err,
                                   "calls": [{k: c[k] for k in ("prompt_tokens", "completion_tokens", "latency_s", "latency_orig_s", "cache_hit")} for c in calls]})
            if parsed is None:
                reasons.append(f"{stage}:{err}")
            else:
                if raw_first is None:
                    raw_first = parsed
                final, used_model = parsed, model
                ok_mode = parsed.intent in allowed
                if not ok_mode:
                    reasons.append(f"{stage}:mode_violation({parsed.intent})")
                low_conf = parsed.confidence < self.cfg.conf_threshold
                if idx + 1 < len(plan) and (not ok_mode or low_conf):
                    reasons.append(f"{stage}:low_confidence({parsed.confidence:.2f})" if low_conf else "")
                    meta["escalated"] = True
                    continue
                break
            if idx + 1 < len(plan):
                meta["escalated"] = True

        if final is None:
            res.warnings.append("llm_failed:" + ";".join(r for r in reasons if r))
            res.clarification_question = DEFAULT_CLARIFY_Q
            meta["latency_s"] = time.time() - t_all
            res.meta = self._finish_meta(meta, used_model)
            return res

        # ---- mode constraint
        intent = final.intent
        if intent not in allowed:
            res.warnings.append(f"mode_violation:{intent}")
            intent = "clarify"
            final = final.model_copy(update={"clarification_question": final.clarification_question or MODE_VIOLATION_Q})
        if self.cfg.clarify_below > 0 and final.confidence < self.cfg.clarify_below and intent != "clarify":
            res.warnings.append(f"low_confidence_clarify:{final.confidence:.2f}")
            intent = "clarify"

        # ---- filters: rules vs LLM (never trust an LLM number that the user did not write)
        f = final.filters.model_copy(deep=True)
        meta["llm_filters_raw"] = final.filters.model_dump()
        pp = parse_price_constraints(q_norm)
        if pp.cue_resolved:
            if (f.min_price, f.max_price) != (pp.min_price, pp.max_price):
                res.warnings.append("price_overridden_by_rules")
            f.min_price, f.max_price = pp.min_price, pp.max_price
        elif not pp.found_amount:
            if f.min_price is not None or f.max_price is not None:
                res.warnings.append("price_removed_not_in_query")
            f.min_price = f.max_price = None
        if not has_numeric_mention(q_norm):
            if f.min_rating is not None or f.min_recommend_ratio is not None:
                res.warnings.append("rating_removed_not_in_query")
            f.min_rating = f.min_recommend_ratio = None
        if f.min_rating is not None:
            if f.min_rating > 5 and f.min_rating <= 100:
                f.min_rating = round(f.min_rating / 20.0, 2)          # percentage-like -> 0-5
            if not (0 <= f.min_rating <= 5):
                f.min_rating = None
        if f.min_recommend_ratio is not None:
            if 1 < f.min_recommend_ratio <= 100:
                f.min_recommend_ratio = round(f.min_recommend_ratio / 100.0, 4)
            if not (0 <= f.min_recommend_ratio <= 1):
                f.min_recommend_ratio = None
        if f.min_price is not None and f.max_price is not None and f.min_price > f.max_price:
            f.min_price, f.max_price = f.max_price, f.min_price
            res.warnings.append("price_bounds_swapped")

        # ---- intent-specific cleanup
        analytics_type = final.analytics_type if intent == "analytics" else None
        if intent == "analytics" and analytics_type is None:
            analytics_type = "other"
        clar_q = final.clarification_question if intent == "clarify" else None
        if intent == "clarify" and not clar_q:
            clar_q = DEFAULT_CLARIFY_Q
        mentions = final.product_mentions

        # ---- product-context validation (flags for the pipeline / UI)
        if intent == "qa" and n_sel == 0 and not mentions:
            res.warnings.append("needs_product:qa_without_selected_or_named_product")
        if intent == "qa" and n_sel > 1:
            res.warnings.append("multiple_products_selected_for_qa")
        if intent == "compare" and (n_sel + len(mentions) if n_sel == 0 else max(n_sel, len(mentions))) < 2:
            res.warnings.append("needs_product:compare_needs_two_products")

        # ---- resolve names against the real dataset
        resolved: Dict[str, Any] = {}
        if self.cat_resolver is not None and f.category_text:
            r = self.cat_resolver.resolve(f.category_text)
            resolved.update(category=r["best"], category_score=r["score"], category_candidates=r["candidates"])
        if self.brand_resolver is not None and f.brand_text:
            r = self.brand_resolver.resolve(f.brand_text)
            resolved.update(brand=r["best"], brand_score=r["score"], brand_candidates=r["candidates"])

        res.intent, res.analytics_type, res.filters = intent, analytics_type, f
        res.semantic_query, res.product_mentions = final.semantic_query, mentions
        res.clarification_question, res.confidence = clar_q, final.confidence
        res.resolved = resolved
        res.data_filters = self.to_data_units(f)
        meta["latency_s"] = time.time() - t_all
        res.meta = self._finish_meta(meta, used_model)
        return res

    # ---------------------------------------------------------------- helpers
    def to_data_units(self, f: Filters) -> Dict[str, Any]:
        k = 10.0 if self.cfg.price_unit_in_data == "rial" else 1.0
        scale = self.cfg.rating_scale_in_data / 5.0
        return {
            "price_min": None if f.min_price is None else f.min_price * k,
            "price_max": None if f.max_price is None else f.max_price * k,
            "rate_min": None if f.min_rating is None else f.min_rating * scale,
            "recommend_ratio_min": f.min_recommend_ratio,
            "price_sensitivity": f.price_sensitivity,
            "satisfaction_level": f.satisfaction_level,
        }

    @staticmethod
    def _finish_meta(meta: Dict[str, Any], used_model: Optional[str]) -> Dict[str, Any]:
        calls = [c for s in meta["stages"] for c in s["calls"]]
        meta["model_used"] = used_model
        meta["n_llm_calls"] = len(calls)
        meta["cache_hits"] = sum(1 for c in calls if c["cache_hit"])
        meta["prompt_tokens"] = sum(c["prompt_tokens"] or 0 for c in calls)
        meta["completion_tokens"] = sum(c["completion_tokens"] or 0 for c in calls)
        meta["latency_orig_s"] = sum(c["latency_orig_s"] or 0.0 for c in calls)
        return meta

    def route_many(self, items: Sequence[Dict[str, Any]], workers: int = 1) -> List[RouteResult]:
        """items: [{"query":..., "mode":..., "selected_product_ids":[...]}]  -> results in the same order."""
        def _one(it):
            return self.route(it["query"], it.get("mode"), it.get("selected_product_ids"))
        if workers <= 1:
            return [_one(it) for it in items]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_one, items))


# ---------------------------------------------------------------------
# module-level convenience: route(query, mode) with a default router
# ---------------------------------------------------------------------
_DEFAULT: Dict[str, Optional[Router]] = {"router": None}


def set_default_router(router: Router) -> None:
    _DEFAULT["router"] = router


def route(query: str, mode: Optional[str] = None, selected_product_ids: Optional[Sequence[Any]] = None) -> RouteResult:
    if _DEFAULT["router"] is None:
        raise RuntimeError("call set_default_router(Router(...)) first (see the router notebook)")
    return _DEFAULT["router"].route(query, mode, selected_product_ids)


# =====================================================================
# 8) Offline fake LLM - ONLY for testing the pipeline logic without API access. Never report its numbers.
# =====================================================================
class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class OfflineFakeClient:
    """Mimics client.chat.completions.create with crude keyword rules + deterministic noise.
    Purpose: let you run/debug the whole notebook offline. Its accuracy numbers are meaningless."""
    def __init__(self, noise: float = 0.15):
        self.noise = noise
        self.chat = _Obj(completions=_Obj(create=self._create))

    @staticmethod
    def _h(s: str) -> float:
        return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF

    def _create(self, **kw):
        user = kw["messages"][-1]["content"]
        first = user.split("\n\nYour previous output")[0]
        payload = json.loads(first)
        q, mode, n = payload["query"], payload["mode"], payload["selected_product_count"]
        h = self._h(q)
        retry = "Your previous output was invalid" in user
        if h < 0.03 and not retry:                                   # simulate broken JSON once
            text = "Sure! here is the answer: {intent: search"
        else:
            conf = 0.92
            f = {"category_text": None, "brand_text": None, "min_price": None, "max_price": None, "price_sensitivity": None,
                 "satisfaction_level": None, "min_rating": None, "min_recommend_ratio": None}
            intent, at = "search", None
            if any(w in q for w in ["هوا", "شعر", "رئیس", "کد ", "دستور پخت", "پرسپولیس", "مرجوع", "سفارشم", "سلام"]):
                intent = "out_of_scope"
            elif mode == "manager" or any(w in q for w in ["شکایت", "ناراضی", "این دسته", "درصد پیشنهاد", "برندها"]):
                intent = "analytics"
                at = ("brand_comparison" if "برند" in q else "high_reviews_low_recommend" if "پیشنهاد" in q
                      else "dissatisfaction_features" if "ویژگی" in q else "top_complaints")
            elif any(w in q for w in ["مقایسه", "کدوم بهتر", "یا "]) or n >= 2:
                intent = "compare"
            elif n == 1 or any(w in q for w in ["نظر", "ایراد", "خریداران", "کاربران", "ارزش خرید"]):
                intent = "qa"
            elif len(q.split()) <= 3:
                intent, conf = "clarify", 0.8
            if "گرون نباشه" in q or "ارزون" in q:
                f["price_sensitivity"] = "high"
                f["max_price"] = 500000                                # deliberate hallucination: the guard must remove it
            if h > 0.85:
                conf = 0.5                                             # low confidence -> exercises the cascade
            if h > 0.93 and intent == "search":
                intent = "qa"                                          # a deliberate mistake
            out = {"intent": intent, "analytics_type": at, "filters": f, "semantic_query": q[:40],
                   "product_mentions": [], "clarification_question": "منظورت چیه؟" if intent == "clarify" else None,
                   "confidence": conf}
            text = json.dumps(out, ensure_ascii=False)
        usage = _Obj(prompt_tokens=len(kw["messages"][0]["content"]) // 4, completion_tokens=len(text) // 4)
        return _Obj(choices=[_Obj(message=_Obj(content=text), finish_reason="stop")], usage=usage)
