"""Import, chunk, store and retrieve Fix-It Desk guides.

Representation: each chunk is stored with a TF-IDF term vector (a sparse vector
of word weights) in SQLite. Retrieval ranks chunks by cosine similarity between
the question's vector and each chunk's vector. These are lexical vectors, not
neural embeddings (see README for why).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

STOP = set(
    "a an and are as at be but by can do does for from has have how i if in into is it its "
    "me my no not of on or our so than that the their them then there these this to too up "
    "us was we what when where which who why will with you your yours".split()
)
MIN_SCORE = 0.08  # below this, the app says it has no guide for the question


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def parse_guide(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    meta_block, body = raw.split("---", 2)[1:]
    meta = dict(
        line.split(":", 1) for line in meta_block.strip().splitlines() if ":" in line
    )
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    sections = re.split(r"^## ", body, flags=re.MULTILINE)
    chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        heading, _, text = section.partition("\n")
        slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
        chunks.append(
            {
                "chunk_id": f"{meta['id']}#{slug}",
                "heading": heading.strip(),
                "text": text.strip(),
            }
        )
    return {"meta": meta, "raw": raw, "chunks": chunks}


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sources (
            source_id TEXT PRIMARY KEY, title TEXT, version TEXT, author TEXT,
            sha256 TEXT, raw TEXT, imported_at TEXT);
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY, source_id TEXT, heading TEXT, text TEXT,
            vector TEXT);
        """
    )
    return conn


def _vectors(texts: list[list[str]]) -> tuple[list[dict], dict]:
    n = len(texts)
    df = Counter(term for toks in texts for term in set(toks))
    idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
    vecs = []
    for toks in texts:
        tf = Counter(toks)
        v = {t: (c / len(toks)) * idf[t] for t, c in tf.items()} if toks else {}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: round(x / norm, 6) for t, x in v.items()})
    return vecs, idf


def import_guides(guide_dir: Path, db_path: Path) -> dict:
    """Import every guide; re-importing the same files replaces, never duplicates."""
    guides = [parse_guide(p) for p in sorted(guide_dir.glob("*.md"))]
    all_chunks = [
        (g["meta"]["id"], c) for g in guides for c in g["chunks"]
    ]
    vecs, idf = _vectors(
        [tokens(c["heading"] + " " + c["text"] + " " + _title(guides, sid))
         for sid, c in all_chunks]
    )
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connect(db_path) as conn:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM sources")
        for g in guides:
            m = g["meta"]
            conn.execute(
                "INSERT INTO sources VALUES (?,?,?,?,?,?,?)",
                (m["id"], m["title"], m["version"], m["author"],
                 hashlib.sha256(g["raw"].encode()).hexdigest(), g["raw"], now),
            )
        for (sid, c), v in zip(all_chunks, vecs):
            conn.execute(
                "INSERT INTO chunks VALUES (?,?,?,?,?)",
                (c["chunk_id"], sid, c["heading"], c["text"], json.dumps(v)),
            )
        conn.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('idf', ?)", (json.dumps(idf),))
    record = {
        "imported_at": now,
        "sources": [
            {"source_id": g["meta"]["id"], "title": g["meta"]["title"],
             "version": g["meta"]["version"], "chunks": len(g["chunks"]),
             "sha256": hashlib.sha256(g["raw"].encode()).hexdigest()}
            for g in guides
        ],
        "total_chunks": len(all_chunks),
        "representation": "TF-IDF term vectors, cosine similarity",
    }
    with connect(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('import_record', ?)",
                     (json.dumps(record),))
    return record


def _title(guides, source_id):
    return next(g["meta"]["title"] for g in guides if g["meta"]["id"] == source_id)


def retrieve(db_path: Path, question: str, k: int = 3) -> list[dict]:
    with connect(db_path) as conn:
        row = conn.execute("SELECT v FROM meta WHERE k='idf'").fetchone()
        if row is None:
            return []
        idf = json.loads(row["v"])
        toks = [t for t in tokens(question) if t in idf]
        if not toks:
            return []
        tf = Counter(toks)
        q = {t: (c / len(toks)) * idf[t] for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in q.values())) or 1.0
        q = {t: x / norm for t, x in q.items()}
        results = []
        for r in conn.execute(
            "SELECT c.chunk_id, c.source_id, c.heading, c.text, c.vector, s.title "
            "FROM chunks c JOIN sources s USING (source_id)"
        ):
            v = json.loads(r["vector"])
            score = sum(x * v.get(t, 0.0) for t, x in q.items())
            results.append({**{k: r[k] for k in ("chunk_id", "source_id", "heading", "text", "title")},
                            "score": round(score, 3)})
    results.sort(key=lambda r: r["score"], reverse=True)
    return [r for r in results[:k] if r["score"] >= MIN_SCORE]
