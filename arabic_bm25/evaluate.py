"""The retrieval metrics, each written out so a reader can check it.

Definitions used here, and the ones the report quotes:
    nDCG@10   graded gain 2^rel - 1, discount 1 / log2(rank + 1), ideal ranking from the judgments
    MAP@100   mean over queries of average precision at the first 100 results
    Recall@100 share of judged-relevant documents that appear in the first 100
    MRR@10    mean of 1 / rank of the first relevant result, zero if none in the top 10
"""
from __future__ import annotations

import math
from collections import defaultdict


def load_qrels(path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            qid, _, docno, relevance = parts[0], parts[1], parts[2], parts[3]
            qrels[qid][docno] = int(relevance)
    return dict(qrels)


def load_topics(path) -> list[tuple[str, str]]:
    topics = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                topics.append((parts[0], parts[1]))
    return topics


def dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))


def ndcg_at_k(ranked: list[str], judgments: dict[str, int], k: int = 10) -> float:
    gains = [2 ** judgments.get(docno, 0) - 1 for docno in ranked[:k]]
    ideal = sorted((2 ** relevance - 1 for relevance in judgments.values()), reverse=True)[:k]
    best = dcg([float(g) for g in ideal])
    return dcg([float(g) for g in gains]) / best if best > 0 else 0.0


def average_precision(ranked: list[str], judgments: dict[str, int], k: int = 100) -> float:
    relevant = {docno for docno, relevance in judgments.items() if relevance > 0}
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, docno in enumerate(ranked[:k], start=1):
        if docno in relevant:
            hits += 1
            total += hits / rank
    return total / min(len(relevant), k)


def recall_at_k(ranked: list[str], judgments: dict[str, int], k: int = 100) -> float:
    relevant = {docno for docno, relevance in judgments.items() if relevance > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: list[str], judgments: dict[str, int], k: int = 10) -> float:
    for rank, docno in enumerate(ranked[:k], start=1):
        if judgments.get(docno, 0) > 0:
            return 1.0 / rank
    return 0.0


def evaluate(run: dict[str, list], qrels: dict[str, dict[str, int]]) -> dict:
    ndcgs, aps, recalls, rrs = [], [], [], []
    for qid, judgments in qrels.items():
        ranked = [docno for docno, _ in run.get(qid, [])]
        ndcgs.append(ndcg_at_k(ranked, judgments))
        aps.append(average_precision(ranked, judgments))
        recalls.append(recall_at_k(ranked, judgments))
        rrs.append(reciprocal_rank(ranked, judgments))
    count = max(len(ndcgs), 1)
    return {
        "queries": len(ndcgs),
        "ndcg@10": sum(ndcgs) / count,
        "map@100": sum(aps) / count,
        "recall@100": sum(recalls) / count,
        "mrr@10": sum(rrs) / count,
    }
