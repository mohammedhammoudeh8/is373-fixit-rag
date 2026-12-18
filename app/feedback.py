"""Anonymous answer feedback (thumbs up/down).

Stored in the same SQLite file but in its own table, which re-importing the guides
never touches. No IP address, browser details or account is recorded: only the
rating, an optional reason and comment, the question and answer text (trimmed),
where the answer came from, and which sources it showed.

Read it on the server:  docker compose exec fixit python -m app.feedback
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REASONS = {"", "Didn't fix it", "Wrong or outdated", "Hard to follow", "Didn't answer my question"}


def _conn(db: Path) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, rating INTEGER, reason TEXT,
        comment TEXT, question TEXT, answer TEXT, label TEXT, sources TEXT)""")
    return c


def record(db: Path, payload: dict) -> int:
    rating = payload.get("rating")
    if rating not in (1, -1):
        raise ValueError("rating must be 1 or -1")
    reason = str(payload.get("reason") or "")
    if reason not in REASONS:
        raise ValueError("unknown reason")
    sources = [str(s)[:120] for s in (payload.get("sources") or [])][:10]
    row = (datetime.now(timezone.utc).isoformat(timespec="seconds"), rating, reason,
           str(payload.get("comment") or "")[:500], str(payload.get("question") or "")[:500],
           str(payload.get("answer") or "")[:2000], str(payload.get("label") or "")[:80], json.dumps(sources))
    with _conn(db) as c:
        return c.execute("INSERT INTO feedback (created_at,rating,reason,comment,question,answer,label,sources) "
                         "VALUES (?,?,?,?,?,?,?,?)", row).lastrowid


def summary(db: Path) -> dict:
    with _conn(db) as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM feedback ORDER BY id DESC")]
    up = sum(r["rating"] == 1 for r in rows)
    return {"total": len(rows), "up": up, "down": len(rows) - up,
            "by_reason": Counter(r["reason"] or "(no reason)" for r in rows if r["rating"] == -1).most_common(),
            "by_label": Counter((r["label"] or "?", "up" if r["rating"] == 1 else "down") for r in rows).most_common(),
            "recent_down": [{k: r[k] for k in ("created_at", "reason", "question", "comment", "label")}
                            for r in rows if r["rating"] == -1][:15]}


if __name__ == "__main__":
    db = Path(os.environ.get("APP_DB", Path(__file__).resolve().parent.parent / "data" / "fixit.sqlite3"))
    s = summary(db)
    print(f"Feedback: {s['total']} total, {s['up']} 👍, {s['down']} 👎")
    for reason, n in s["by_reason"]:
        print(f"  👎 {reason}: {n}")
    print("\nRecent 👎 (question → reason):")
    for r in s["recent_down"]:
        print(f"  {r['created_at'][:16]}  {r['question'][:70]!r} → {r['reason'] or '-'} {('· ' + r['comment'][:60]) if r['comment'] else ''}")
    sys.exit(0)
