"""Fix-It Desk RAG: ask a question, see the retrieved passages and the generated answer."""

import json
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from app.llm import generate
from app.rag import connect, retrieve

ROOT = Path(__file__).resolve().parent.parent
DB = Path(os.environ.get("APP_DB", ROOT / "data" / "fixit.sqlite3"))
REPO = "https://github.com/mohammedhammoudeh8/is373-fixit-rag"
app = FastAPI(title="Fix-It Desk RAG")

CSS = """
:root{--ink:#13293D;--paper:#F4F7FA;--accent:#1D62A0;--muted:#5b6b7a}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:var(--paper);color:var(--ink);line-height:1.55}
header{background:var(--ink);color:#fff;padding:14px 20px}header a{color:#fff;margin-right:16px;text-decoration:none;font-weight:600}
main{max-width:900px;margin:0 auto;padding:24px 20px 60px}h1{margin:.2em 0}.muted{color:var(--muted)}
.card{background:#fff;border:1px solid #d9e2ea;border-radius:12px;padding:18px;margin:16px 0}
.tag{display:inline-block;font-size:12px;font-weight:700;padding:2px 8px;border-radius:99px;background:#e3eef8;color:var(--accent)}
.warn{background:#fff4e0;color:#8a5300}input[type=text]{width:100%;padding:12px;font-size:16px;border:1px solid #b9c7d4;border-radius:8px}
button{margin-top:10px;background:var(--accent);color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:16px;font-weight:600;cursor:pointer}
pre{white-space:pre-wrap;background:#0f1d2b;color:#e6eef6;padding:14px;border-radius:8px;overflow-x:auto;font-size:13px}
.steps{white-space:pre-line}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #e1e8ee;vertical-align:top}a{color:var(--accent)}
"""


def chunk_href(chunk_id: str) -> str:
    """Chunk IDs contain '#', which a browser would treat as a page fragment, so encode it (#2)."""
    return "/chunks/" + quote(chunk_id, safe="")


def page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)} · Fix-It Desk</title>
<style>{CSS}</style></head><body><header><a href="/">Fix-It Desk · Ask</a><a href="/sources">Sources</a>
<a href="/import-record">Import record</a><a href="{REPO}">Code</a></header><main>{body}</main></body></html>""")


FORM = """<form method="post" action="/ask"><label for="q"><strong>Describe your tech problem</strong></label>
<input id="q" name="question" type="text" required maxlength="300" value="{q}"
placeholder="e.g. The printer says offline and nothing prints"><button type="submit">Ask Fix-It Desk</button></form>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return page("Ask", f"""<p class="tag">IS373 Build · individual RAG app</p>
<h1>Something broke? Ask Fix-It Desk.</h1>
<p class="muted">Answers come only from five troubleshooting guides I wrote. Each answer shows the passage it used.
If no guide covers your question, it says so.</p><div class="card">{FORM.format(q="")}</div>
<p class="muted">Try: "My laptop won't see the office internet" · "How do I reset my password?" · "What's the guest Wi-Fi password?"</p>""")


@app.post("/ask", response_class=HTMLResponse)
def ask(question: str = Form(...)):
    question = question.strip()[:300]
    passages = retrieve(DB, question)
    result = generate(question, passages) if passages else {
        "answer": "I don't have a guide that covers that. Please contact IT.",
        "model": "none (no passage passed the retrieval threshold, so the model was not called)",
        "error": None}
    rows = "".join(
        f"""<div class="card"><span class="tag">score {p['score']}</span>
<strong> <a href="{chunk_href(p['chunk_id'])}">{escape(p['chunk_id'])}</a></strong>
<div class="muted">{escape(p['title'])} · {escape(p['heading'])}</div><p class="steps">{escape(p['text'])}</p></div>"""
        for p in passages) or '<p class="card">No passage scored above the threshold.</p>'
    if result["error"]:
        answer = f'<div class="card warn"><strong>Generation unavailable:</strong> {escape(result["error"])}. Retrieval above is real.</div>'
    else:
        answer = f'<div class="card"><p class="muted">Model: {escape(str(result["model"]))}</p><pre>{escape(result["answer"])}</pre></div>'
    return page("Answer", f"""<div class="card">{FORM.format(q=escape(question))}</div>
<h2>1. Passages the app found</h2>{rows}<h2>2. Answer generated from those passages</h2>{answer}""")


@app.get("/api/ask")
def api_ask(q: str):
    passages = retrieve(DB, q)
    return {"question": q, "passages": passages,
            "generation": generate(q, passages) if passages else None}


@app.get("/sources", response_class=HTMLResponse)
def sources():
    with connect(DB) as conn:
        rows = conn.execute(
            "SELECT s.source_id, s.title, s.version, s.author, s.imported_at, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.source_id=s.source_id) n FROM sources s ORDER BY s.source_id").fetchall()
    trs = "".join(f"<tr><td><a href='/sources/{escape(r['source_id'])}'>{escape(r['source_id'])}</a></td>"
                  f"<td>{escape(r['title'])}</td><td>v{escape(r['version'])}</td><td>{r['n']}</td>"
                  f"<td>{escape(r['imported_at'])}</td></tr>" for r in rows)
    return page("Sources", f"""<h1>Imported sources</h1><p class="muted">Five synthetic guides written by Mohamad Hammoudeh for IS373,
so they are permitted to store and show. No private or employer data.</p><div class="card"><table>
<tr><th>ID</th><th>Title</th><th>Version</th><th>Chunks</th><th>Imported</th></tr>{trs}</table></div>""")


@app.get("/sources/{source_id}", response_class=HTMLResponse)
def source(source_id: str):
    with connect(DB) as conn:
        s = conn.execute("SELECT * FROM sources WHERE source_id=?", (source_id,)).fetchone()
        chunks = conn.execute("SELECT chunk_id FROM chunks WHERE source_id=?", (source_id,)).fetchall()
    if s is None:
        raise HTTPException(404)
    links = " · ".join(f"<a href='{chunk_href(c['chunk_id'])}'>{escape(c['chunk_id'])}</a>" for c in chunks)
    return page(s["title"], f"""<h1>{escape(s['title'])}</h1><p class="muted">{escape(s['source_id'])} · v{escape(s['version'])} ·
sha256 {escape(s['sha256'][:16])}…</p><p>Stored chunks: {links}</p><pre>{escape(s['raw'])}</pre>""")


@app.get("/chunks/{chunk_id:path}", response_class=HTMLResponse)
def chunk(chunk_id: str):
    with connect(DB) as conn:
        c = conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
    if c is None:
        raise HTTPException(404)
    vec = json.loads(c["vector"])
    top = dict(sorted(vec.items(), key=lambda kv: kv[1], reverse=True)[:12])
    stored = {"chunk_id": c["chunk_id"], "source_id": c["source_id"], "heading": c["heading"],
              "text": c["text"], "vector_terms": len(vec), "top_vector_weights": top}
    return page(c["chunk_id"], f"""<h1>Stored chunk</h1><p class="muted">Exactly what the import saved in SQLite
(vector shortened to its 12 heaviest terms).</p><pre>{escape(json.dumps(stored, indent=2))}</pre>
<p><a href="/sources/{escape(c['source_id'])}">Open the full source guide →</a></p>""")


@app.get("/import-record", response_class=HTMLResponse)
def import_record():
    with connect(DB) as conn:
        row = conn.execute("SELECT v FROM meta WHERE k='import_record'").fetchone() if conn.execute(
            "SELECT name FROM sqlite_master WHERE name='meta'").fetchone() else None
    body = escape(json.dumps(json.loads(row["v"]), indent=2)) if row else "Not imported yet."
    return page("Import record", f"<h1>Import record</h1><p class='muted'>Written by the trusted command <code>python -m app.importer</code>.</p><pre>{body}</pre>")


@app.get("/health")
def health():
    return JSONResponse({"ok": True})
