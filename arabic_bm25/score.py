"""Okapi BM25, written from the formula.

    score(q, d) = sum over t in q of  idf(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |d| / avgdl))
    idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))

The only clever part is that postings are packed arrays, so scoring a query
touches the postings of its own terms and nothing else.
"""
from __future__ import annotations

import heapq
import math
import sqlite3
from array import array

from .index import docnos, lengths as doc_lengths, meta, postings
from .normalize import query_tokens


def idf(documents: int, df: int) -> float:
    return math.log(1.0 + (documents - df + 0.5) / (df + 0.5))


def score_query(conn: sqlite3.Connection, query: str, k1: float = 1.2, b: float = 0.75,
                limit: int = 100, documents: int | None = None, average_length: float | None = None,
                lengths: array | None = None) -> list[tuple[str, float]]:
    info = meta(conn)
    documents = documents or int(info["documents"])
    average_length = average_length or float(info["average_length"])
    if lengths is None:
        lengths = doc_lengths(conn)

    scores: dict[int, float] = {}
    for term in dict.fromkeys(query_tokens(query)):
        ids, tfs, df = postings(conn, term)
        if df == 0:
            continue
        weight = idf(documents, df)
        for position in range(df):
            doc_id = ids[position]
            tf = tfs[position]
            length = lengths[doc_id]
            scores[doc_id] = scores.get(doc_id, 0.0) + weight * (tf * (k1 + 1)) / (
                tf + k1 * (1 - b + b * length / average_length))

    top = heapq.nlargest(limit, scores.items(), key=lambda item: item[1])
    names = docnos(conn, [doc_id for doc_id, _ in top])
    return [(names.get(doc_id, ""), round(value, 4)) for doc_id, value in top]


def score_batch(conn: sqlite3.Connection, queries: list[tuple[str, str]], k1: float = 1.2,
                b: float = 0.75, limit: int = 100) -> dict[str, list[tuple[str, float]]]:
    info = meta(conn)
    documents = int(info["documents"])
    average_length = float(info["average_length"])
    lengths = doc_lengths(conn)
    return {
        qid: score_query(conn, text, k1, b, limit, documents, average_length, lengths)
        for qid, text in queries
    }


def score_batch_fast(conn: sqlite3.Connection, queries: list[tuple[str, str]], k1: float = 1.2,
                     b: float = 0.75, limit: int = 100) -> dict[str, list[tuple[str, float]]]:
    """The same formula, vectorised with numpy.

    A pure-Python loop over the postings of 393 queries is minutes of work; adding
    the term contribution into one float array is milliseconds per query. The
    arithmetic is identical, which the tests check against score_query on a small
    index.
    """
    import numpy as np

    info = meta(conn)
    documents = int(info["documents"])
    average_length = float(info["average_length"])
    length_array = np.zeros(documents + 1, dtype=np.float32)
    for rowid, length in conn.execute("SELECT rowid, length FROM docs"):
        length_array[rowid] = length

    results: dict[str, list[tuple[str, float]]] = {}
    for qid, text in queries:
        scores = np.zeros(documents + 1, dtype=np.float32)
        scores[0] = -np.inf  # rowid 0 does not exist; without this it can enter the top k
        for term in dict.fromkeys(query_tokens(text)):
            ids, tfs, df = postings(conn, term)
            if df == 0:
                continue
            doc_ids = np.frombuffer(ids, dtype=np.int32)
            freqs = np.frombuffer(tfs, dtype=np.uint16).astype(np.float32)
            weight = idf(documents, df)
            denominator = freqs + k1 * (1 - b + b * length_array[doc_ids] / average_length)
            scores[doc_ids] += weight * (freqs * (k1 + 1)) / denominator
        keep = min(limit, documents - 1)
        top = np.argpartition(-scores, keep)[:limit]
        top = top[np.argsort(-scores[top])]
        top = [int(i) for i in top if np.isfinite(scores[i])]  # drop the sentinel row and unscored docs
        names = docnos(conn, top)
        results[qid] = [(names.get(i, ""), round(float(scores[i]), 4)) for i in top]
    return results
