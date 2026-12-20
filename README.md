# arabic-bm25-search

BM25 ranking over Arabic documents, written in plain Python with no
dependencies. It indexes a JSONL corpus, normalises Arabic (tashkeel, alef and
ya forms, ta marbuta), drops stopwords, and ranks documents for a query.

BM25 is the ranking function behind most search engines before neural
retrieval: term frequency, weighted by how rare the term is, corrected for
document length. Writing it by hand makes the formula visible instead of hidden
behind a library call.

## Install and run

```bash
git clone https://github.com/cleversami9-bit/arabic-bm25-search
cd arabic-bm25-search
pip install -r requirements.txt      # pytest only, no runtime deps

python -m arabic_bm25 search --index data/corpus.jsonl --query "التعلم الآلي" --k 3
#   5.9704  d-ml  التعلم الآلي

python -m arabic_bm25 search --index data/corpus.jsonl --query "كيف أسترجع النصوص؟" --json
python -m arabic_bm25 build  --index data/corpus.jsonl --out /tmp/index.json
```

As a library:

```python
from arabic_bm25 import BM25Index

index = BM25Index()                      # k1=1.5, b=0.75
index.add("d1", "الاسترجاع المعزز يجمع بين البحث والتوليد", title="RAG")
index.add("d2", "Docker يحزم التطبيق في صورة واحدة", title="Docker")
index.search("البحث", k=3)               # [('d1', 1.24...)]
```

## The formula

```
idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))
score(d, q) = Σ_t idf(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |d| / avgdl))
```

`k1=1.5` controls term-frequency saturation, `b=0.75` controls length
normalisation. The IDF form is the Lucene one, so it stays positive for terms
that appear in more than half the documents.

## What is real, what is not

- The tokeniser, the index, the scoring, the CLI and the JSON serialisation all
  run here and are covered by tests. No search library is used or mocked.
- `data/corpus.jsonl` is **12 short Arabic documents I wrote** about topics I
  work on. It is a demo corpus, not a benchmark: the ranking tests check
  specific expected documents, and they are the only quality claim made.
- No stemming inside the index (tokens are normalised, not stemmed), no
  synonyms, no phrase queries, no incremental updates after `build`. For a real
  collection you would want an inverted index on disk; this one scans every
  document per query, which is fine for thousands of documents, not millions.

## Tests

```bash
python -m pytest -q     # 13 tests
```

They cover normalisation, stopword handling, duplicate-id rejection, known
rankings on the demo corpus, IDF monotonicity, empty and unknown queries, `k`
limiting, score ordering, JSON round-trip, and both CLI commands.

CI runs the same command on Python 3.10 and 3.12.

## License

MIT.
