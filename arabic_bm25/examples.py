"""Worked examples for the results page: real queries, real passages, real misses.

Two things are collected here:
- a sample of queries with their top passages and the passage text, so a reader can
  judge the ranking instead of trusting a number
- the distribution of per-query nDCG@10, including the queries that scored zero,
  because a mean hides how often the system returns nothing useful
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from . import evaluate as metrics
from . import index, score

SHOW = 6
MISSES = 3


def fetch_texts(shards: list[Path], wanted: set[str]) -> dict[str, str]:
    """One pass over the corpus for the passages we want to show."""
    found: dict[str, str] = {}
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record["docid"] in wanted:
                    found[record["docid"]] = record["text"]
                    if len(found) == len(wanted):
                        return found
    return found


def collect(conn, qrels: dict, topics: list[tuple[str, str]], shards: list[Path],
            k1: float, b: float, sample_seed: int = 7) -> dict:
    run = score.score_batch_fast(conn, topics, k1, b, 100)
    per_query = []
    for qid, text in topics:
        judgments = qrels.get(qid, {})
        if not judgments:
            continue
        ranked = [docno for docno, _ in run.get(qid, [])]
        per_query.append({
            "qid": qid,
            "query": text,
            "ndcg@10": metrics.ndcg_at_k(ranked, judgments),
            "relevant": sum(1 for relevance in judgments.values() if relevance > 0),
            "top": run.get(qid, [])[:3],
        })
    scored = sorted(per_query, key=lambda row: -row["ndcg@10"])
    hits = scored[:SHOW]
    misses = [row for row in sorted(per_query, key=lambda row: row["ndcg@10"]) if row["ndcg@10"] == 0][:MISSES]

    wanted = {docno for row in hits for docno, _ in row["top"]}
    texts = fetch_texts(shards, wanted)
    for row in hits:
        row["passages"] = [{"docno": docno, "score": value, "text": texts.get(docno, "")[:400]}
                           for docno, value in row["top"]]

    zero = sum(1 for row in per_query if row["ndcg@10"] == 0)
    under = sum(1 for row in per_query if row["ndcg@10"] < 0.1)
    return {
        "queries_scored": len(per_query),
        "zero_ndcg": zero,
        "under_0.1_ndcg": under,
        "median_ndcg": sorted(row["ndcg@10"] for row in per_query)[len(per_query) // 2],
        "examples": [{k: v for k, v in row.items() if k != "top"} for row in hits],
        "misses": misses,
    }
