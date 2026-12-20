"""CLI: python -m arabic_bm25 search --index data/corpus.jsonl --query '...'"""
from __future__ import annotations

import argparse
import json
import sys

from .index import BM25Index


def load(path: str) -> BM25Index:
    index = BM25Index()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            index.add(row["doc_id"], row["text"], row.get("title", ""))
    return index


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="BM25 search over Arabic documents.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="rank documents for a query")
    s.add_argument("--index", required=True, help="JSONL corpus: doc_id, title, text")
    s.add_argument("--query", required=True)
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--json", action="store_true")

    b = sub.add_parser("build", help="build and save a serialised index")
    b.add_argument("--index", required=True)
    b.add_argument("--out", required=True)

    args = p.parse_args(argv)
    index = load(args.index)

    if args.command == "build":
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(index.to_json())
        print(f"indexed {index.size} documents -> {args.out}")
        return 0

    hits = index.search(args.query, k=args.k)
    if args.json:
        print(json.dumps({"query": args.query,
                          "results": [{"doc_id": d, "score": round(s, 4)} for d, s in hits]},
                         ensure_ascii=False, indent=2))
    else:
        if not hits:
            print("no matches")
        for doc_id, score in hits:
            print(f"{score:8.4f}  {doc_id}  {index.docs[doc_id].title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
