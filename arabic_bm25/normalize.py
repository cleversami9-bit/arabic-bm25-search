"""Arabic folding for retrieval, and the reason for each step.

The same folding must be applied to documents and to queries, otherwise a query
for الفندق never matches a document that writes إلفندق.
"""
from __future__ import annotations

import re
import unicodedata

TASHKEEL = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = re.compile("\u0640")
ARABIC_PUNCT = re.compile("[\u060C\u061B\u061F\u066A-\u066D\u06D4]")
NON_WORD = re.compile(r"[^\w\s\u0600-\u06FF]")
WHITESPACE = re.compile(r"\s+")

DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
EXT_DIGITS = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}

# A short stopword list, written out rather than downloaded, because a retrieval
# number that depends on a list nobody can inspect is not reproducible.
STOPWORDS = frozenset("""
في من على الى إلى عن مع هذا هذه ذلك تلك التي الذي الذين هو هي هم ان أن إن كان كانت
يكون تكون ما لا لم لن قد كل بعض غير بين حتى او أو ثم كما عند لدى منذ هل ماذا كيف اين أين
""".split())


def normalise(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(DIGITS).translate(EXT_DIGITS)
    text = TASHKEEL.sub("", text)
    text = TATWEEL.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
    text = ARABIC_PUNCT.sub(" ", text)
    text = NON_WORD.sub(" ", text)
    return WHITESPACE.sub(" ", text).strip()


def tokens(text: str) -> list[str]:
    return [token for token in normalise(text).split() if token not in STOPWORDS and len(token) > 1]


def query_tokens(text: str) -> list[str]:
    """Queries get the same folding; only stopwords and single characters go."""
    return tokens(text)
