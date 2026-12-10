"""Import, chunk, store and retrieve Fix-It Desk guides.

Representation (v2): each chunk is stored with its term counts and length in
SQLite. Retrieval ranks chunks with BM25, the ranking function classic search
engines use: it rewards rare words, stops rewarding a word after a few repeats,
and doesn't favour long sections just for being long. Before ranking, the
question is expanded with a small IT synonym list ("can't get online" also
searches "wifi network internet") so everyday words reach the right guide.

To avoid guessing, a result must clear two bars: a minimum BM25 score
(normalised to 0-1), and it must match at least one *specific* word from the
question, not just generic words like "office" or "time".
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
    "us was we what when where which who why will with you your yours im ive dont cant wont "
    "isnt doesnt didnt just keep keeps get got any all some also says said think".split()
)
# Common in the guides but say nothing about *which* problem someone has.
GENERIC = set(
    "office work time left help need please thing anything everything something computer "
    "laptop pc device use using try new old day today now still again way make".split()
)
K1, B = 1.2, 0.75
MIN_SCORE = 0.22   # normalised BM25 (0-1); below this the app says it has no guide
LONE_WORD_SCORE = 0.40  # a match on just one specific word must be this strong
VERSION = "BM25 with IT synonym expansion (v2)"

# Everyday phrasing -> words the guides use. Phrases are matched before single words.
SYNONYMS = {
    "get online": "wifi internet network connect", "call it": "contact", "call the it": "contact",
    "didnt work": "contact", "still not working": "contact", "doesnt work": "contact",
    "log in": "sign password account", "login": "sign password account",
    "sign in": "sign password account",
    "locked out": "lockout locked password", "remote access": "vpn",
    "blue screen": "crash bluescreen", "verification code": "code authenticator mfa",
    "work from home": "vpn home", "shared drive": "vpn shared drive",
    "second screen": "monitor external display", "break room": "",
    "internet": "wifi network", "online": "wifi internet", "wireless": "wifi",
    "password": "password", "forgot": "password reset",
    "scam": "phishing suspicious", "sketchy": "phishing suspicious", "phishy": "phishing",
    "fake": "phishing suspicious", "pretending": "phishing suspicious", "gift": "phishing",
    "hacked": "phishing password", "spam": "phishing suspicious",
    "rebooted": "crash restart", "rebooting": "crash restart", "crashed": "crash",
    "crashing": "crash", "frozen": "freeze crash", "freezing": "freeze slow", "freezes": "freeze slow", "dead": "power crash",
    "laggy": "slow", "lag": "slow", "sluggish": "slow",
    "mic": "microphone", "hear": "sound audio microphone", "sound": "audio",
    "speakers": "speaker sound audio", "headset": "headphone microphone",
    "zoom": "meeting camera microphone", "webcam": "camera", "video": "camera meeting",
    "display": "monitor screen", "screen": "monitor display", "dock": "docking",
    "remote": "vpn", "authenticator": "mfa code", "2fa": "mfa code", "otp": "code mfa",
    "outbox": "outlook email", "emails": "email outlook", "mail": "email outlook",
    "sync": "onedrive", "sharepoint": "onedrive shared",
    "install": "install company portal", "admin": "administrator install",
    "printing": "printer print",
}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf) and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def tokens(text: str) -> list[str]:
    text = text.lower().replace("'", "").replace("’", "").replace("wi-fi", "wifi")
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text) if w not in STOP and len(w) > 1]


GENERIC = {_stem(w) for w in GENERIC}


def expand(question: str) -> tuple[list[str], list[str]]:
    """Return (the question's own words, extra synonym words)."""
    text = question.lower().replace("'", "").replace("wi-fi", "wifi")
    extra = []
    for phrase, more in sorted(SYNONYMS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            extra += tokens(more)
    own = tokens(question)
    return own, [t for t in extra if t not in own]


def parse_guide(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    meta_block, body = raw.split("---", 2)[1:]
    meta = dict(
        line.split(":", 1) for line in meta_block.strip().splitlines() if ":" in line
    )
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    chunks = []
    for section in re.split(r"^## ", body, flags=re.MULTILINE):
        section = section.strip()
        if not section:
            continue
        heading, _, text = section.partition("\n")
        slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
        chunks.append({"chunk_id": f"{meta['id']}#{slug}", "heading": heading.strip(),
                       "text": text.strip()})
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
        CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
        """
    )
    return conn


def _chunk_terms(title: str, heading: str, text: str) -> list[str]:
    # The guide title counts twice: it names the problem, so it's the strongest signal.
    return tokens(title) * 2 + tokens(heading) + tokens(text)


def import_guides(guide_dir: Path, db_path: Path) -> dict:
    """Import every guide; re-importing the same files replaces, never duplicates."""
    guides = [parse_guide(p) for p in sorted(guide_dir.glob("*.md"))]
    rows = [(g, c, _chunk_terms(g["meta"]["title"], c["heading"], c["text"]))
            for g in guides for c in g["chunks"]]
    n = len(rows)
    df = Counter(t for _, _, terms in rows for t in set(terms))
    idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
    avgdl = sum(len(terms) for _, _, terms in rows) / max(n, 1)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connect(db_path) as conn:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM sources")
        for g in guides:
            m = g["meta"]
            conn.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?)",
                         (m["id"], m["title"], m["version"], m["author"],
                          hashlib.sha256(g["raw"].encode()).hexdigest(), g["raw"], now))
        for g, c, terms in rows:
            stored = {"len": len(terms), "tf": dict(Counter(terms))}
            conn.execute("INSERT INTO chunks VALUES (?,?,?,?,?)",
                         (c["chunk_id"], g["meta"]["id"], c["heading"], c["text"],
                          json.dumps(stored)))
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('idf', ?)", (json.dumps(idf),))
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('avgdl', ?)", (json.dumps(avgdl),))
        record = {
            "imported_at": now,
            "sources": [{"source_id": g["meta"]["id"], "title": g["meta"]["title"],
                         "version": g["meta"]["version"], "chunks": len(g["chunks"]),
                         "sha256": hashlib.sha256(g["raw"].encode()).hexdigest()}
                        for g in guides],
            "total_chunks": n,
            "representation": VERSION,
        }
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('import_record', ?)",
                     (json.dumps(record),))
    return record


def term_weights(stored: dict, idf: dict, avgdl: float) -> dict:
    """BM25 weight of each word in a chunk (what the chunk page shows)."""
    dl = stored["len"]
    return {t: idf.get(t, 0) * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / avgdl))
            for t, f in stored["tf"].items()}


def retrieve(db_path: Path, question: str, k: int = 3) -> list[dict]:
    with connect(db_path) as conn:
        row = conn.execute("SELECT v FROM meta WHERE k='idf'").fetchone()
        if row is None:
            return []
        idf = json.loads(row["v"])
        avgdl = json.loads(conn.execute("SELECT v FROM meta WHERE k='avgdl'").fetchone()["v"])
        own, extra = expand(question)
        own = [t for t in own if t in idf]
        extra = [t for t in extra if t in idf]
        # Original words count fully; synonym words count half.
        query = Counter({t: 1.0 for t in own})
        for t in extra:
            query[t] = max(query[t], 0.5)
        if not query:
            return []
        specific = {t for t in own + extra if t not in GENERIC}
        # Best score a chunk could get: every query word, saturated. Used to scale to 0-1.
        ceiling = sum(w * idf[t] * (K1 + 1) for t, w in query.items()) or 1.0
        results = []
        for r in conn.execute(
            "SELECT c.chunk_id, c.source_id, c.heading, c.text, c.vector, s.title "
            "FROM chunks c JOIN sources s USING (source_id)"
        ):
            stored = json.loads(r["vector"])
            weights = term_weights({"len": stored["len"],
                                    "tf": {t: stored["tf"][t] for t in query if t in stored["tf"]}},
                                   idf, avgdl)
            matched = set(weights)
            hits = matched & specific
            if not hits:
                continue
            score = sum(query[t] * w for t, w in weights.items()) / ceiling
            # One shared word ("report", "order") is weak evidence on its own.
            if len(hits) == 1 and score < LONE_WORD_SCORE:
                continue
            results.append({**{k: r[k] for k in ("chunk_id", "source_id", "heading", "text", "title")},
                            "score": round(score, 3),
                            "matched": sorted(matched)})
    results.sort(key=lambda r: r["score"], reverse=True)
    return [r for r in results[:k] if r["score"] >= MIN_SCORE]
