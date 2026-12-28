"""Download the Arabic part of the MIRACL corpus and its dev judgments.

    python fetch_data.py

MIRACL Arabic: 2,061,414 passages, 393 development queries with human relevance
judgments. Public, research use; see the README for attribution.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path("data/miracl/ar")
BASE_CORPUS = "https://huggingface.co/datasets/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-ar"
BASE_TOPICS = "https://huggingface.co/datasets/miracl/miracl/resolve/main/miracl-v1.0-ar"

FILES = [
    (f"{BASE_CORPUS}/docs-{i}.jsonl.gz", f"docs-{i}.jsonl.gz") for i in range(5)
] + [
    (f"{BASE_TOPICS}/qrels/qrels.miracl-v1.0-ar-dev.tsv", "qrels-dev.tsv"),
    (f"{BASE_TOPICS}/topics/topics.miracl-v1.0-ar-dev.tsv", "topics-dev.tsv"),
]


def download(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"  have {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"  get  {target.name}")
    with urllib.request.urlopen(url, timeout=300) as response, open(target, "wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    print(f"  {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    for url, name in FILES:
        download(url, ROOT / name)
    print("next: python -m arabic_bm25 build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
