import json
import subprocess
import sys
from pathlib import Path

import pytest

from arabic_bm25 import BM25Index, normalize, tokenize

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus.jsonl"


def load_corpus() -> BM25Index:
    index = BM25Index()
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        index.add(row["doc_id"], row["text"], row["title"])
    return index


def test_normalize_folds_forms():
    assert normalize("الأَلْف") == "الالف"
    assert normalize("مدرسة") == "مدرسه"
    assert normalize("Docker") == "docker"


def test_tokenize_drops_stopwords():
    assert tokenize("التعلم في المدارس") == ["التعلم", "المدارس"]
    assert tokenize("التعلم في المدارس", drop_stopwords=False) == ["التعلم", "في", "المدارس"]


def test_corpus_loads():
    assert load_corpus().size == 12


def test_duplicate_doc_id_rejected():
    index = BM25Index()
    index.add("a", "نص")
    with pytest.raises(ValueError):
        index.add("a", "نص اخر")


def test_known_query_ranks_the_right_document_first():
    hits = load_corpus().search("التعلم الآلي", k=3)
    assert hits, "expected at least one hit"
    assert hits[0][0] == "d-ml"


def test_retrieval_question_finds_the_retrieval_document():
    hits = load_corpus().search("كيف أسترجع النصوص وأجيب مع الاقتباس؟", k=3)
    assert hits[0][0] == "d-rag"


def test_rare_terms_get_higher_idf():
    index = load_corpus()
    assert index.idf("pytest") > index.idf("docker")


def test_empty_query_and_unknown_terms_return_nothing():
    index = load_corpus()
    assert index.search("") == []
    assert index.search("في من على") == []
    assert index.search("زبرجد") == []


def test_k_limits_results():
    hits = load_corpus().search("البيانات", k=2)
    assert len(hits) <= 2
    assert all(score > 0 for _, score in hits)


def test_scores_are_sorted_descending():
    hits = load_corpus().search("البيانات الاختبارات النموذج", k=5)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_json_roundtrip_preserves_ranking():
    index = load_corpus()
    clone = BM25Index.from_json(index.to_json())
    assert clone.size == index.size
    assert clone.search("البيانات", k=3) == index.search("البيانات", k=3)


def test_cli_search_json():
    out = subprocess.run(
        [sys.executable, "-m", "arabic_bm25", "search", "--index", str(CORPUS),
         "--query", "التعلم الآلي", "--k", "2", "--json"],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(out.stdout)
    assert payload["results"][0]["doc_id"] == "d-ml"


def test_cli_build(tmp_path):
    out_file = tmp_path / "index.json"
    subprocess.run(
        [sys.executable, "-m", "arabic_bm25", "build", "--index", str(CORPUS), "--out", str(out_file)],
        capture_output=True, text=True, check=True,
    )
    assert out_file.exists()
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(payload["docs"]) == 12
