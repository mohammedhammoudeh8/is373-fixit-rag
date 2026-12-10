"""Score retrieval on eval/questions.json.  python -m eval.run [guides_dir]

hit@1: the expected guide is the top result.  hit@3: it's in the top three.
abstain: for questions no guide covers, the app returns nothing instead of guessing.
"""

import json
import sys
import tempfile
from pathlib import Path

from app.rag import import_guides, retrieve

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text())["questions"]
HELDOUT = json.loads((ROOT / "eval" / "heldout.json").read_text())["questions"]


def evaluate(db: Path, questions=None) -> dict:
    rows = []
    for item in (questions or QUESTIONS):
        hits = retrieve(db, item["q"])
        got = [h["source_id"] for h in hits]
        exp = item["expected"]
        rows.append({"q": item["q"], "expected": exp, "got": got[:3],
                     "top_score": hits[0]["score"] if hits else None,
                     "hit1": bool(exp) and got[:1] == [exp],
                     "hit3": bool(exp) and exp in got[:3],
                     "abstained": exp is None and not got})
    answerable = [r for r in rows if r["expected"]]
    unanswerable = [r for r in rows if not r["expected"]]
    return {
        "answerable": len(answerable), "unanswerable": len(unanswerable),
        "hit_at_1": round(sum(r["hit1"] for r in answerable) / len(answerable), 3),
        "hit_at_3": round(sum(r["hit3"] for r in answerable) / len(answerable), 3),
        "abstain_rate": round(sum(r["abstained"] for r in unanswerable) / len(unanswerable), 3),
        "rows": rows,
    }


if __name__ == "__main__":
    guides = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "guides"
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "eval.sqlite3"
        import_guides(guides, db)
        res = evaluate(db)
        held = evaluate(db, HELDOUT)
    print("tuning set:", json.dumps({k: v for k, v in res.items() if k != "rows"}))
    print("held-out:  ", json.dumps({k: v for k, v in held.items() if k != "rows"}))
    res["rows"] += held["rows"]
    for r in res["rows"]:
        ok = r["hit1"] or r["abstained"]
        print(("PASS " if ok else "MISS ") + f"{r['q'][:60]:60} expected={r['expected']} got={r['got']} top={r['top_score']}")
