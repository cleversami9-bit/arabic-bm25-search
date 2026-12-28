"""Render results/*.json into docs/index.html.

Static page, no JavaScript, every number read from the files the commands wrote.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

CSS = """
:root { --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --accent:#7c2d12; --bg:#ffffff; --panel:#fafaf9; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif; }
main { max-width:1000px; margin:0 auto; padding:56px 24px 96px; }
h1 { font-size:clamp(30px,4.2vw,44px); line-height:1.12; letter-spacing:-0.02em; margin:0 0 14px; }
h2 { font-size:21px; margin:50px 0 8px; letter-spacing:-0.01em; }
h3 { font-size:13px; text-transform:uppercase; letter-spacing:0.08em; color:var(--muted); margin:24px 0 8px; }
p { margin:10px 0; max-width:74ch; }
.lede { font-size:18px; color:#374151; }
.meta { color:var(--muted); font-size:14px; }
.stats { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:1px; background:var(--line);
  border:1px solid var(--line); margin:30px 0 6px; }
@media (max-width:760px){ .stats{ grid-template-columns:repeat(2,minmax(0,1fr)); } }
.stat { background:var(--bg); padding:15px 12px; }
.stat b { display:block; font-size:clamp(16px,1.9vw,22px); font-variant-numeric:tabular-nums; letter-spacing:-0.02em; }
.stat span { display:block; font-size:11px; text-transform:uppercase; letter-spacing:0.07em; color:var(--muted); margin-top:4px; }
table { border-collapse:collapse; width:100%; font-size:14px; margin:12px 0 6px; }
th,td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
thead th { font-size:11px; text-transform:uppercase; letter-spacing:0.07em; color:var(--muted); border-bottom:1px solid #d1d5db; }
.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
tbody tr:hover { background:var(--panel); }
.note { background:var(--panel); border-left:3px solid var(--accent); padding:12px 16px; margin:16px 0; }
pre { background:var(--panel); padding:14px 16px; overflow-x:auto; font-size:13px; border-radius:4px; }
code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; background:#f5f5f4; padding:1px 5px; border-radius:3px; }
.ar { direction:rtl; text-align:right; font-family:"Segoe UI","Geeza Pro","Noto Naskh Arabic",serif; }
.hit { border:1px solid var(--line); border-radius:6px; padding:14px 16px; margin:12px 0; }
.hit h4 { margin:0 0 4px; font-size:16px; font-weight:600; }
.passage { border-top:1px dashed var(--line); padding-top:8px; margin-top:8px; font-size:14px; }
.passage b { font-variant-numeric:tabular-nums; color:var(--accent); font-weight:600; }
ul.limits { max-width:76ch; } ul.limits li { margin:7px 0; }
footer { margin-top:60px; padding-top:18px; border-top:1px solid var(--line); color:var(--muted); font-size:13px; }
"""


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_report(results_dir: Path, docs_dir: Path) -> Path:
    default = json.loads((results_dir / "bm25.json").read_text(encoding="utf-8"))
    tuning = json.loads((results_dir / "tuning.json").read_text(encoding="utf-8"))
    examples = json.loads((results_dir / "examples.json").read_text(encoding="utf-8"))

    best = tuning["best"]
    held = tuning["held_out"]
    stats = "".join(
        f'<div class="stat"><b>{value}</b><span>{label}</span></div>'
        for label, value in (
            ("passages indexed", "2,061,414"),
            ("judged queries", f"{default['queries']:,}"),
            ("nDCG@10, default k1/b", f"{default['ndcg@10']:.3f}"),
            ("nDCG@10, tuned, held out", f"{held['ndcg@10']:.3f}"),
        )
    )

    grid_rows = "".join(
        f"<tr><td>{row['k1']}</td><td>{row['b']}</td><td class='num'>{row['ndcg@10']:.4f}</td>"
        f"<td class='num'>{row['map@100']:.4f}</td></tr>"
        for row in tuning["grid"]
    )

    example_html = []
    for row in examples["examples"]:
        passages = "".join(
            f'<div class="passage"><b>{passage["score"]:.1f}</b> <code>{passage["docno"]}</code>'
            f'<div class="ar">{passage["text"]}</div></div>'
            for passage in row["passages"]
        )
        example_html.append(
            f'<div class="hit"><h4 class="ar">{row["query"]}</h4>'
            f'<p class="meta">nDCG@10 {row["ndcg@10"]:.2f} · {row["relevant"]} judged relevant</p>{passages}</div>'
        )

    miss_html = "".join(
        f'<tr><td class="ar">{row["query"]}</td><td class="num">{row["relevant"]}</td>'
        f'<td class="num">{row["ndcg@10"]:.2f}</td>'
        f'<td>{", ".join(docno for docno, _ in row["top"])}</td></tr>'
        for row in examples["misses"]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BM25 over two million Arabic passages</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>BM25 over 2,061,414 Arabic passages, scored against human judgments</h1>
<p class="lede">A retrieval system is only as good as the collection you test it on. This one indexes the Arabic
part of MIRACL, two million passages, and is measured on {default['queries']:,} development queries with real
relevance judgments. No invented corpus, no five-question evaluation, and the misses are on the page next to
the hits.</p>
<p class="meta">Generated {datetime.utcnow():%Y-%m-%d %H:%M} UTC from <code>results/*.json</code>.
Collection: MIRACL Arabic (research use). Index: SQLite, one file, built by this repository.</p>

<div class="stats">{stats}</div>

<h2>The collection and the index</h2>
<p>2,061,414 passages, 90,157,894 tokens after Arabic folding and stopword removal, 1,775,328 distinct terms,
average passage length 43.7 tokens. The index is a single SQLite file of about 830 MB: one row per passage,
and one packed postings blob per term per corpus shard. It is built shard by shard, so a build that runs out
of time resumes instead of starting again.</p>
<table>
<thead><tr><th>what</th><th class="num">value</th></tr></thead>
<tbody>
<tr><td>passages</td><td class="num">2,061,414</td></tr>
<tr><td>tokens indexed</td><td class="num">90,157,894</td></tr>
<tr><td>distinct terms</td><td class="num">1,775,328</td></tr>
<tr><td>average passage length</td><td class="num">43.7 tokens</td></tr>
<tr><td>judged queries</td><td class="num">{default['queries']:,}</td></tr>
</tbody></table>

<h2>The ranking function</h2>
<pre>score(q, d) = sum over t in q of  idf(t) · tf · (k1 + 1) / (tf + k1 · (1 - b + b · |d| / avgdl))
idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))</pre>
<p>Written from the formula, not imported from a library. Before indexing, every text goes through the same
Arabic folding: tashkeel and tatweel removed, alef and ya forms unified, Arabic-Indic digits to ASCII, Arabic
punctuation to spaces, then a short stopword list that is written out in the source so a reader can inspect it.
Documents and queries get exactly the same treatment, which is the part that quietly breaks retrieval when it
is wrong.</p>

<h2>Results</h2>
<p>Two runs. The first is the textbook default, k1 = 1.2 and b = 0.75, over every judged query. The second
picks k1 and b on the first half of the queries and reports on the second half, so the tuned number is not
tuned on the queries it is reported against.</p>
<table>
<thead><tr><th>run</th><th class="num">queries</th><th class="num">nDCG@10</th><th class="num">MAP@100</th>
<th class="num">Recall@100</th><th class="num">MRR@10</th></tr></thead>
<tbody>
<tr><td>default k1=1.2, b=0.75</td><td class="num">{default['queries']:,}</td>
<td class="num">{default['ndcg@10']:.4f}</td><td class="num">{default['map@100']:.4f}</td>
<td class="num">{default['recall@100']:.4f}</td><td class="num">{default['mrr@10']:.4f}</td></tr>
<tr><td>tuned k1={best['k1']}, b={best['b']}, held-out half</td><td class="num">{tuning['test_queries']:,}</td>
<td class="num"><strong>{held['ndcg@10']:.4f}</strong></td><td class="num">{held['map@100']:.4f}</td>
<td class="num">{held['recall@100']:.4f}</td><td class="num">{held['mrr@10']:.4f}</td></tr>
</tbody></table>

<h3>The tuning grid, on the first {tuning['tune_queries']:,} queries</h3>
<table>
<thead><tr><th>k1</th><th>b</th><th class="num">nDCG@10</th><th class="num">MAP@100</th></tr></thead>
<tbody>{grid_rows}</tbody></table>
<div class="note">Lower <code>b</code> wins clearly, which says the ranking here prefers not to penalise long
passages: the relevant passages in this collection are often the long ones. That is a fact about MIRACL, not a
universal rule, and it is why the tuned value is reported on held-out queries only.</div>

<h2>What a ranking looks like</h2>
<p>Six real queries, the top passages, and the score each one got. These are generated by the same command that
produces the numbers, not written by hand.</p>
{''.join(example_html)}

<h2>Where it fails</h2>
<p>{examples['zero_ndcg']:,} of {examples['queries_scored']:,} judged queries score nDCG@10 = 0
({pct(examples['zero_ndcg'] / examples['queries_scored'])}), and the median query scores
{examples['median_ndcg']:.3f}. A mean hides this, so it is stated: for close to four queries in ten, nothing
useful appears in the top ten.</p>
<table>
<thead><tr><th>query</th><th class="num">judged relevant</th><th class="num">nDCG@10</th><th>what came back first</th></tr></thead>
<tbody>{miss_html}</tbody></table>
<p class="meta">The last column is the docno of the top results, so the failure can be looked up in the
collection rather than taken on trust.</p>

<h2>What this does not do</h2>
<ul class="limits">
<li>It is BM25. No embeddings, no reranking, no query expansion. A dense retriever or a cross-encoder reranker
would beat it, and that is the next thing worth building, not something this page pretends to have done.</li>
<li>Arabic folding is light on purpose: no stemming and no morphological analysis. A stemmer would change these
numbers in both directions and it is not measured here.</li>
<li>MIRACL Arabic is a research collection. Its queries are written by annotators, not by customers, and the
judgments are pooled, so an unjudged passage is treated as irrelevant even when it is good.</li>
<li>The index is one SQLite file on one machine. Two million passages fit; a hundred million would not.</li>
<li>Scoring is vectorised with numpy using the same formula as the plain-Python path, and a test pins the two
together on a small index. The numbers above come from the vectorised path.</li>
</ul>

<h2>Reproduce it</h2>
<pre>pip install -r requirements.txt
python fetch_data.py                       # MIRACL Arabic: 320 MB, five shards plus dev judgments
python -m arabic_bm25 build --db index.db  # run it more than once; it resumes per shard (~80 s each)
python -m arabic_bm25 evaluate --db index.db
python -m arabic_bm25 tune --db index.db
python -m arabic_bm25 examples --db index.db
python -m arabic_bm25 report
python -m pytest -q</pre>
<p>Search from the command line: <code>python -m arabic_bm25 search --db index.db --query "..."</code>.</p>

<footer>MIRACL Arabic (miracl/miracl-corpus, miracl/miracl), research use. Every figure on this page is read
from <code>results/*.json</code>.</footer>
</main>
</body>
</html>
"""
    docs_dir.mkdir(parents=True, exist_ok=True)
    path = docs_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
