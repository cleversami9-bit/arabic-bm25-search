# BM25 over 2,061,414 Arabic passages, scored against human judgments

A retrieval system is only as good as the collection you test it on. This one indexes the Arabic part of
MIRACL, two million passages, and is measured on 2,896 development queries with real relevance judgments.

**Results page:** https://cleversami9-bit.github.io/arabic-bm25-search/

It replaces a version with a 12-document corpus and no judgments at all, where "ranking quality" could not be
measured and the search box was the only evidence.

## Results

| run | queries | nDCG@10 | MAP@100 | Recall@100 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| default k1=1.2, b=0.75 | 2,896 | 0.2892 | 0.2468 | 0.6813 | 0.3003 |
| tuned k1=0.9, b=0.5, held-out half | 1,448 | **0.3590** | 0.3062 | 0.7584 | 0.3767 |

k1 and b are picked on the first half of the queries and reported on the second half, so the tuned number is
not tuned on the queries it is reported against. Lower `b` wins clearly: in this collection the relevant
passages are often the long ones.

Where it fails, stated plainly: 1,124 of 2,896 judged queries score nDCG@10 = 0, and the median query scores
0.301. For close to four queries in ten, nothing useful appears in the top ten. The page shows three of those
misses with the documents that came back instead.

## The collection and the index

| | |
| --- | --- |
| passages | 2,061,414 |
| tokens indexed | 90,157,894 (after folding and stopwords) |
| distinct terms | 1,775,328 |
| average passage length | 43.7 tokens |
| judged queries | 2,896 (MIRACL Arabic dev) |
| index | one SQLite file, about 830 MB |
| build | shard by shard, ~80 s per shard, resumable |

MIRACL Arabic: <https://huggingface.co/datasets/miracl/miracl-corpus>, judgments and topics from
<https://huggingface.co/datasets/miracl/miracl>. Research use.

## Method

```
score(q, d) = sum over t in q of  idf(t) · tf · (k1 + 1) / (tf + k1 · (1 − b + b · |d| / avgdl))
idf(t)      = ln(1 + (N − df + 0.5) / (df + 0.5))
```

Written from the formula. Before indexing, every text goes through the same Arabic folding: tashkeel and
tatweel removed, alef and ya forms unified, Arabic-Indic digits to ASCII, Arabic punctuation to spaces, then a
short stopword list written out in `arabic_bm25/normalize.py` so a reader can inspect it. Documents and queries
get exactly the same treatment.

Two scoring paths, one formula: a plain-Python loop (readable, used by the tests) and a numpy version (fast
enough for 2,896 queries over two million passages). A test pins them together on a small index.

## Run it

```bash
pip install -r requirements.txt
python fetch_data.py                        # MIRACL Arabic: 320 MB, five shards plus dev judgments
python -m arabic_bm25 build --db index.db   # run it more than once; it resumes per shard
python -m arabic_bm25 evaluate --db index.db
python -m arabic_bm25 tune --db index.db
python -m arabic_bm25 examples --db index.db
python -m arabic_bm25 report
python -m pytest -q
```

Search:

```bash
python -m arabic_bm25 search --db index.db --query "متى تأسست منظمة الاوبك" --limit 5
```

Each step writes its own JSON under `results/`, and the page is a rendering of those files. Nothing on it is
typed by hand.

## Tests

12 tests, aimed at the parts that fail quietly:

- Arabic folding: alef and ya unification, tashkeel, tatweel, Arabic-Indic digits, stopwords, short tokens
- the index: every passage stored, postings merged across shards, a rebuild resuming instead of duplicating
- the BM25 score recomputed in the test from the formula and the stored lengths, then compared to the code
- the numpy path and the plain-Python path retrieving the same documents with the same scores
- the metrics: nDCG, average precision, recall and reciprocal rank against worked examples, and `evaluate`
  counting a judged query with no run as zero instead of skipping it

## What this does not do

- It is BM25: no embeddings, no reranking, no query expansion.
- Arabic folding is light on purpose. No stemming, no morphological analysis; a stemmer would move these
  numbers in both directions and it is not measured here.
- MIRACL's judgments are pooled, so an unjudged passage counts as irrelevant even when it is good.
- One SQLite file on one machine. Two million passages fit; a hundred million would not.
- The build needs about 1 GB of free disk per 700 MB of index and is designed for a small machine: shard by
  shard, resumable, WAL journalling (a killed build once corrupted the file with journalling off).

## Layout

```
arabic_bm25/
  normalize.py  Arabic folding and the stopword list
  index.py      SQLite schema, shard-by-shard build, resumable
  score.py      BM25 from the formula, plain and vectorised
  evaluate.py   nDCG@10, MAP@100, Recall@100, MRR@10
  examples.py   worked queries and the per-query nDCG distribution
  report.py     the results page
  cli.py        build / search / evaluate / tune / examples / report
fetch_data.py   downloads MIRACL Arabic and the dev judgments
docs/           index.html (generated)
results/        bm25.json, tuning.json, examples.json (generated)
tests/          12 tests
```
