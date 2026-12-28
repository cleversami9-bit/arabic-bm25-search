"""The inverted index: built shard by shard, stored in SQLite.

A two-million-passage corpus is 106 million postings. Holding all of them in
Python while building does not fit in a small machine, so the index is built one
shard at a time: each shard produces its own packed postings, and a query merges
the (at most five) blobs for a term. Memory stays flat, and the index is a single
SQLite file a reader can open and inspect.

    docs(rowid, docno, length)                  one row per passage
    postings(term, shard, df, ids BLOB, tfs BLOB)  packed doc ids and term frequencies
    terms(term, df)                             document frequency across all shards
    meta(key, value)                            corpus size, average length, build time
"""
from __future__ import annotations

import gzip
import json
import sqlite3
import time
from array import array
from pathlib import Path

from .normalize import tokens

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (rowid INTEGER PRIMARY KEY, docno TEXT NOT NULL, length INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS postings (term TEXT NOT NULL, shard INTEGER NOT NULL, df INTEGER NOT NULL,
                       ids BLOB NOT NULL, tfs BLOB NOT NULL, PRIMARY KEY (term, shard));
CREATE TABLE IF NOT EXISTS terms (term TEXT PRIMARY KEY, df INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def iter_passages(shard: Path):
    with gzip.open(shard, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            yield record["docid"], record["text"]


def build(shards: list[Path], db_path: Path, batch: int = 100_000, progress=None) -> dict:
    started = time.time()
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA)
    conn.execute("PRAGMA journal_mode=WAL")  # OFF corrupts the file when a build is killed
    conn.execute("PRAGMA synchronous=FULL")  # a killed build must keep the shards it finished

    # resumable: a shard already in the index is skipped, so a build that runs out
    # of time continues where it stopped instead of starting again
    done = {row[0] for row in conn.execute("SELECT DISTINCT shard FROM postings")}
    doc_id = conn.execute("SELECT count(*) FROM docs").fetchone()[0]
    total_tokens = conn.execute("SELECT coalesce(sum(length), 0) FROM docs").fetchone()[0]
    for shard_index, shard in enumerate(shards):
        if shard_index in done:
            if progress:
                progress(shard_index, doc_id, 0, time.time() - started)
            continue
        postings: dict[str, list] = {}
        doc_rows = []
        for docno, text in iter_passages(shard):
            doc_id += 1
            terms = tokens(text)
            total_tokens += len(terms)
            doc_rows.append((doc_id, docno, len(terms)))
            counts: dict[str, int] = {}
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
            for term, freq in counts.items():
                entry = postings.get(term)
                if entry is None:
                    postings[term] = entry = [array("i"), array("H")]
                entry[0].append(doc_id)
                entry[1].append(freq if freq < 65535 else 65535)
            if len(doc_rows) >= batch:
                conn.executemany("INSERT INTO docs VALUES (?,?,?)", doc_rows)
                doc_rows.clear()
        if doc_rows:
            conn.executemany("INSERT INTO docs VALUES (?,?,?)", doc_rows)
        conn.executemany(
            "INSERT INTO postings VALUES (?,?,?,?,?)",
            [(term, shard_index, len(ids), ids.tobytes(), tfs.tobytes())
             for term, (ids, tfs) in postings.items()])
        conn.commit()
        if progress:
            progress(shard_index, doc_id, len(postings), time.time() - started)
        del postings
    done_after = {row[0] for row in conn.execute("SELECT DISTINCT shard FROM postings")}
    if len(done_after) < len(shards):
        conn.close()
        return {"complete": False, "documents": doc_id,
                "shards_done": len(done_after), "shards_total": len(shards)}

    conn.execute("DELETE FROM terms")
    conn.execute("INSERT INTO terms SELECT term, sum(df) FROM postings GROUP BY term")
    meta = {
        "documents": str(doc_id),
        "tokens": str(total_tokens),
        "average_length": f"{total_tokens / max(doc_id, 1):.4f}",
        "terms": str(conn.execute("SELECT count(*) FROM terms").fetchone()[0]),
        "build_seconds": f"{time.time() - started:.1f}",
    }
    conn.execute("DELETE FROM meta")
    conn.executemany("INSERT INTO meta VALUES (?,?)", meta.items())
    conn.commit()
    conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_docno ON docs(docno)")
    conn.commit()
    conn.close()
    return {k: (float(v) if "." in v else int(v)) for k, v in meta.items()}


def load(db_path: Path) -> sqlite3.Connection:
    if not Path(db_path).exists():
        raise FileNotFoundError(f"no index at {db_path}; run `python -m arabic_bm25 build` first")
    conn = sqlite3.connect(str(db_path))
    return conn


def meta(conn: sqlite3.Connection) -> dict:
    return dict(conn.execute("SELECT key, value FROM meta"))


def postings(conn: sqlite3.Connection, term: str) -> tuple[array, array, int]:
    """Merge the per-shard blobs for one term into one pair of arrays."""
    ids = array("i")
    tfs = array("H")
    df = 0
    for _shard, part_df, ids_blob, tfs_blob in conn.execute(
            "SELECT shard, df, ids, tfs FROM postings WHERE term = ? ORDER BY shard", (term,)):
        part_ids = array("i")
        part_ids.frombytes(ids_blob)
        part_tfs = array("H")
        part_tfs.frombytes(tfs_blob)
        ids.extend(part_ids)
        tfs.extend(part_tfs)
        df += part_df
    return ids, tfs, df


def lengths(conn: sqlite3.Connection) -> array:
    values = array("i", bytes(4 * (conn.execute("SELECT count(*) FROM docs").fetchone()[0] + 1)))
    for rowid, length in conn.execute("SELECT rowid, length FROM docs"):
        values[rowid] = length
    return values


def docnos(conn: sqlite3.Connection, rowids: list[int]) -> dict[int, str]:
    if not rowids:
        return {}
    placeholders = ",".join("?" * len(rowids))
    return dict(conn.execute(f"SELECT rowid, docno FROM docs WHERE rowid IN ({placeholders})", rowids))
