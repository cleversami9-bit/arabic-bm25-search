"""BM25 ranking over Arabic documents, in plain Python.

BM25 scores a document by how often the query terms appear in it, weighted by
how rare each term is across the collection, and corrected for document length
so long documents do not win just by being long.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

DIACRITICS = re.compile("[\u064b-\u0652\u0670\u06d6-\u06ed]")
SPLIT = re.compile(r"[\s\u060c\u061b\u061f.,!?؛،:\"'()\[\]\-]+")



def normalize(text: str) -> str:
    text = text.lower()
    text = DIACRITICS.sub("", text).replace("\u0640", "")
    for form in "\u0622\u0623\u0625\u0671":
        text = text.replace(form, "\u0627")
    text = text.replace("\u0649", "\u064a").replace("\u0629", "\u0647")
    return text


# Stopwords are stored already normalised, so they match normalised tokens.
_STOPWORD_SOURCE = """في من على الى عن مع هذا هذه ذلك التي الذي ان أن إن كان كانت
هو هي هم ما لا لم لن قد كل بعض غير بين عند ثم أو او و"""
STOPWORDS = frozenset(normalize(w) for w in _STOPWORD_SOURCE.split())


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = [t for t in SPLIT.split(normalize(text)) if t]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


@dataclass
class Document:
    doc_id: str
    text: str
    title: str = ""


@dataclass
class BM25Index:
    k1: float = 1.5
    b: float = 0.75
    drop_stopwords: bool = True
    docs: dict[str, Document] = field(default_factory=dict)
    _tf: dict[str, Counter] = field(default_factory=dict, repr=False)
    _df: Counter = field(default_factory=Counter, repr=False)
    _len: dict[str, int] = field(default_factory=dict, repr=False)
    _avgdl: float = 0.0

    # ---- building -------------------------------------------------------
    def add(self, doc_id: str, text: str, title: str = "") -> None:
        if doc_id in self.docs:
            raise ValueError(f"duplicate doc_id: {doc_id}")
        tokens = tokenize(title + " " + text, self.drop_stopwords)
        self.docs[doc_id] = Document(doc_id, text, title)
        self._tf[doc_id] = Counter(tokens)
        self._len[doc_id] = len(tokens)
        for term in set(tokens):
            self._df[term] += 1
        self._avgdl = sum(self._len.values()) / len(self._len) if self._len else 0.0

    @property
    def size(self) -> int:
        return len(self.docs)

    def idf(self, term: str) -> float:
        """Lucene-style IDF: always positive, grows as the term gets rarer."""
        n = self.size
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    # ---- searching ------------------------------------------------------
    def score(self, doc_id: str, query_tokens: list[str]) -> float:
        tf = self._tf[doc_id]
        dl = self._len[doc_id]
        total = 0.0
        for term in query_tokens:
            f = tf.get(term, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1.0))
            total += self.idf(term) * (f * (self.k1 + 1)) / denom
        return total

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        query_tokens = tokenize(query, self.drop_stopwords)
        if not query_tokens:
            return []
        scored = [(doc_id, self.score(doc_id, query_tokens)) for doc_id in self.docs]
        scored = [(d, s) for d, s in scored if s > 0]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    # ---- persistence ----------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(
            {"k1": self.k1, "b": self.b, "drop_stopwords": self.drop_stopwords,
             "docs": [{"doc_id": d.doc_id, "title": d.title, "text": d.text}
                      for d in self.docs.values()]},
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, payload: str) -> "BM25Index":
        raw = json.loads(payload)
        index = cls(k1=raw["k1"], b=raw["b"], drop_stopwords=raw["drop_stopwords"])
        for doc in raw["docs"]:
            index.add(doc["doc_id"], doc["text"], doc.get("title", ""))
        return index
