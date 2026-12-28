"""build / search / evaluate / tune / report.

`tune` is deliberately split: it picks k1 and b on the first half of the dev
queries and reports the score on the second half, because tuning and reporting on
the same queries would flatter the numbers for no reason.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import evaluate as metrics
from . import index, report, score

SHARDS = sorted(Path("data/miracl/ar").glob("docs-*.jsonl.gz"))
DB = Path("index.db")
QRELS = Path("data/miracl/ar/qrels-dev.tsv")
TOPICS = Path("data/miracl/ar/topics-dev.tsv")


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_build(args: argparse.Namespace) -> int:
    shards = sorted(Path(args.shards).glob("docs-*.jsonl.gz"))
    if not shards:
        print(f"no shards under {args.shards}; run fetch_data.py first")
        return 2
    started = time.time()

    def progress(shard: int, docs: int, terms: int, elapsed: float) -> None:
        print(f"  shard {shard}: {docs:,} passages indexed, {terms:,} terms in this shard, {elapsed:.0f}s", flush=True)

    info = index.build(shards, Path(args.db), progress=progress)
    print(json.dumps(info, indent=2))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    conn = index.load(Path(args.db))
    for docno, value in score.score_query(conn, args.query, args.k1, args.b, args.limit):
        print(f"{value:8.3f}  {docno}")
    return 0


def subset(qrels: dict, topics: list[tuple[str, str]]) -> dict:
    """Only the judged queries this run answered: averaging over queries with no
    run silently reports a score that is too low."""
    ids = {qid for qid, _ in topics}
    return {qid: judgments for qid, judgments in qrels.items() if qid in ids}


def cmd_evaluate(args: argparse.Namespace) -> int:
    conn = index.load(Path(args.db))
    qrels = metrics.load_qrels(Path(args.qrels))
    topics = metrics.load_topics(Path(args.topics))
    started = time.time()
    run = score.score_batch_fast(conn, topics, args.k1, args.b, args.limit)
    result = metrics.evaluate(run, subset(qrels, topics))
    result.update({"k1": args.k1, "b": args.b, "queries": len(topics),
                   "seconds": round(time.time() - started, 1)})
    write(Path(args.out), result)
    print(json.dumps(result, indent=2))
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    conn = index.load(Path(args.db))
    qrels = metrics.load_qrels(Path(args.qrels))
    topics = metrics.load_topics(Path(args.topics))
    half = len(topics) // 2
    tune_topics, test_topics = topics[:half], topics[half:]
    tune_qrels = subset(qrels, tune_topics)
    test_qrels = subset(qrels, test_topics)
    grid = []
    best = None
    for k1 in (0.9, 1.2, 1.5):
        for b in (0.5, 0.75, 0.9):
            started = time.time()
            run = score.score_batch_fast(conn, tune_topics, k1, b, args.limit)
            result = metrics.evaluate(run, tune_qrels)
            grid.append({"k1": k1, "b": b, "ndcg@10": result["ndcg@10"], "map@100": result["map@100"],
                         "seconds": round(time.time() - started, 1)})
            print(f"k1={k1} b={b}  tune nDCG@10 {result['ndcg@10']:.4f}  MAP@100 {result['map@100']:.4f}"
                  f"  ({grid[-1]['seconds']}s)", flush=True)
            if best is None or result["ndcg@10"] > best[0]["ndcg@10"]:
                best = (result, k1, b)
    held_out = metrics.evaluate(score.score_batch_fast(conn, test_topics, best[1], best[2], args.limit), test_qrels)
    payload = {
        "tune_queries": len(tune_topics),
        "test_queries": len(test_topics),
        "grid": grid,
        "best": {"k1": best[1], "b": best[2], "tune": best[0]},
        "held_out": held_out,
    }
    write(Path(args.out), payload)
    print(f"held out: nDCG@10 {held_out['ndcg@10']:.4f}  MAP@100 {held_out['map@100']:.4f}"
          f"  Recall@100 {held_out['recall@100']:.4f}")
    return 0


def cmd_examples(args: argparse.Namespace) -> int:
    from . import examples as example_mod

    conn = index.load(Path(args.db))
    qrels = metrics.load_qrels(Path(args.qrels))
    topics = metrics.load_topics(Path(args.topics))
    shards = sorted(Path(args.shards).glob("docs-*.jsonl.gz"))
    payload = example_mod.collect(conn, qrels, topics, shards, args.k1, args.b)
    write(Path(args.out), payload)
    print(f"{payload['queries_scored']} queries scored, {payload['zero_ndcg']} with nDCG@10 = 0, "
          f"median {payload['median_ndcg']:.3f}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(f"report: {report.write_report(Path('results'), Path('docs'))}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arabic_bm25", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build the index from the MIRACL shards")
    build.add_argument("--shards", default="data/miracl/ar")
    build.add_argument("--db", default=str(DB))
    build.set_defaults(func=cmd_build)

    search = sub.add_parser("search", help="rank passages for one query")
    search.add_argument("--query", required=True)
    search.add_argument("--db", default=str(DB))
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--k1", type=float, default=1.2)
    search.add_argument("--b", type=float, default=0.75)
    search.set_defaults(func=cmd_search)

    ev = sub.add_parser("evaluate", help="score the run against the dev judgments")
    ev.add_argument("--db", default=str(DB))
    ev.add_argument("--qrels", default=str(QRELS))
    ev.add_argument("--topics", default=str(TOPICS))
    ev.add_argument("--limit", type=int, default=100)
    ev.add_argument("--k1", type=float, default=1.2)
    ev.add_argument("--b", type=float, default=0.75)
    ev.add_argument("--out", default="results/bm25.json")
    ev.set_defaults(func=cmd_evaluate)

    tune = sub.add_parser("tune", help="pick k1 and b on half the queries, report on the other half")
    tune.add_argument("--db", default=str(DB))
    tune.add_argument("--qrels", default=str(QRELS))
    tune.add_argument("--topics", default=str(TOPICS))
    tune.add_argument("--limit", type=int, default=100)
    tune.add_argument("--out", default="results/tuning.json")
    tune.set_defaults(func=cmd_tune)

    ex = sub.add_parser("examples", help="worked examples and the per-query nDCG distribution")
    ex.add_argument("--db", default=str(DB))
    ex.add_argument("--qrels", default=str(QRELS))
    ex.add_argument("--topics", default=str(TOPICS))
    ex.add_argument("--shards", default="data/miracl/ar")
    ex.add_argument("--k1", type=float, default=0.9)
    ex.add_argument("--b", type=float, default=0.5)
    ex.add_argument("--out", default="results/examples.json")
    ex.set_defaults(func=cmd_examples)

    rep = sub.add_parser("report", help="render docs/index.html from results/")
    rep.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
