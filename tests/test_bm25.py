"""Tests for the parts that fail quietly: folding, postings, the formula, the metrics."""
import gzip
import json
from pathlib import Path

import pytest

from arabic_bm25 import evaluate as metrics
from arabic_bm25 import index, score
from arabic_bm25.normalize import normalise, tokens


def make_shard(path: Path, passages: list[tuple[str, str]]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for docid, text in passages:
            handle.write(json.dumps({"docid": docid, "text": text}, ensure_ascii=False) + "\n")
    return path


PASSAGES = [
    ("1#0", "الفندق ممتاز والخدمة سريعة في عمان"),
    ("2#0", "الفندق سيئ والخدمة بطيئة"),
    ("3#0", "مطعم لذيذ في عمان قريب من الفندق"),
]


@pytest.fixture(scope="module")
def small_index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("index")
    shard = make_shard(folder / "docs-0.jsonl.gz", PASSAGES)
    db = folder / "index.db"
    index.build([shard], db)
    return db


def test_folding_unifies_alef_and_strips_tashkeel():
    assert normalise("إلفندق") == normalise("الفندق")
    assert normalise("الفُنْدُق") == "الفندق"
    assert normalise("ممتـــاز") == "ممتاز"
    assert normalise("٢٠٢٦") == "2026"


def test_stopwords_and_short_tokens_are_dropped():
    assert tokens("الفندق في عمان") == ["الفندق", "عمان"]
    assert tokens("ما هو") == []


def test_index_stores_every_passage(small_index):
    conn = index.load(small_index)
    info = index.meta(conn)
    assert int(info["documents"]) == 3
    assert conn.execute("SELECT count(*) FROM docs").fetchone()[0] == 3
    assert conn.execute("SELECT count(*) FROM terms").fetchone()[0] > 0


def test_postings_merge_across_shards(tmp_path):
    shard_a = make_shard(tmp_path / "docs-0.jsonl.gz", PASSAGES[:1])
    shard_b = make_shard(tmp_path / "docs-1.jsonl.gz", PASSAGES[1:])
    db = tmp_path / "index.db"
    index.build([shard_a, shard_b], db)
    conn = index.load(db)
    ids, tfs, df = index.postings(conn, "الفندق")
    assert df == 3, "the same term in two shards must merge into one df"
    assert len(ids) == len(tfs) == 3


def test_rebuild_resumes_instead_of_starting_over(tmp_path):
    shard_a = make_shard(tmp_path / "docs-0.jsonl.gz", PASSAGES[:1])
    shard_b = make_shard(tmp_path / "docs-1.jsonl.gz", PASSAGES[1:])
    db = tmp_path / "index.db"
    first = index.build([shard_a, shard_b], db)
    assert first.get("complete", True) is True
    docs_before = first["documents"]
    # a second call must not duplicate the passages it already indexed
    index.build([shard_a, shard_b], db)
    conn = index.load(db)
    assert conn.execute("SELECT count(*) FROM docs").fetchone()[0] == docs_before


def test_bm25_formula_by_hand(small_index):
    """The score is recomputed here from the formula and the stored lengths.

    The implementation is not asked what it thinks; the arithmetic is done again
    in the test, with the same numbers taken from the index.
    """
    import math

    conn = index.load(small_index)
    info = index.meta(conn)
    documents = int(info["documents"])
    average = float(info["average_length"])
    ids, tfs, df = index.postings(conn, "الفندق")
    k1, b = 1.2, 0.75
    weight = math.log(1 + (documents - df + 0.5) / (df + 0.5))
    expected = {}
    for doc_id, tf in zip(ids, tfs):
        length = conn.execute("SELECT length FROM docs WHERE rowid = ?", (doc_id,)).fetchone()[0]
        docno = conn.execute("SELECT docno FROM docs WHERE rowid = ?", (doc_id,)).fetchone()[0]
        expected[docno] = weight * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * length / average))

    ranked = dict(score.score_query(conn, "الفندق", k1=k1, b=b, limit=3))
    for docno, value in expected.items():
        assert ranked[docno] == pytest.approx(value, abs=1e-3)
    assert ranked["2#0"] > ranked["1#0"], "the shorter passage should win on length normalisation"


def test_vectorised_scorer_matches_the_plain_one(small_index):
    conn = index.load(small_index)
    queries = [("q1", "الفندق في عمان"), ("q2", "الخدمة بطيئة")]
    plain = score.score_batch(conn, queries, 1.2, 0.75, 10)
    fast = score.score_batch_fast(conn, queries, 1.2, 0.75, 10)
    for qid, results in plain.items():
        plain_scores = {docno: value for docno, value in results if value > 0}
        fast_scores = {docno: value for docno, value in fast[qid] if value > 0}
        assert set(plain_scores) == set(fast_scores), "the two paths must retrieve the same documents"
        for docno, value in plain_scores.items():
            assert abs(value - fast_scores[docno]) < 0.01
        # and in the same order
        assert [d for d, v in results if v > 0] == [d for d, v in fast[qid] if v > 0]


def test_ndcg_matches_a_worked_example():
    judgments = {"a": 2, "b": 1, "c": 0}
    assert metrics.ndcg_at_k(["a", "b", "c"], judgments) == pytest.approx(1.0)
    worse = metrics.ndcg_at_k(["c", "b", "a"], judgments)
    assert 0.0 < worse < 1.0


def test_average_precision_and_recall():
    judgments = {"a": 1, "b": 1, "c": 0}
    assert metrics.average_precision(["a", "b", "c"], judgments) == pytest.approx(1.0)
    assert metrics.average_precision(["c", "a", "b"], judgments) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert metrics.recall_at_k(["c", "a"], judgments) == pytest.approx(0.5)


def test_reciprocal_rank():
    judgments = {"a": 1}
    assert metrics.reciprocal_rank(["b", "a"], judgments) == pytest.approx(0.5)
    assert metrics.reciprocal_rank(["b", "c"], judgments) == 0.0


def test_evaluate_only_counts_judged_queries():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": [("a", 1.0)]}
    result = metrics.evaluate(run, qrels)
    assert result["queries"] == 2
    assert result["ndcg@10"] == pytest.approx(0.5), "q2 has no run and must count as zero"


def test_empty_query_returns_nothing(small_index):
    conn = index.load(small_index)
    assert score.score_query(conn, "", limit=5) == []
    assert score.score_query(conn, "كلمة-غير-موجودة-ابدا", limit=5) == []
