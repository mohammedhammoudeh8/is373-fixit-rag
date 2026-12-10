"""Fix-It Desk RAG: ask a question, get an answer with numbered citations to the guide
passages it used, follow up, or turn it into a drafted IT ticket."""

import json
import os
import re
import tempfile
from html import escape
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from app.llm import generate
from app.rag import VERSION, connect, import_guides, retrieve, term_weights

ROOT = Path(__file__).resolve().parent.parent
DB = Path(os.environ.get("APP_DB", ROOT / "data" / "fixit.sqlite3"))
REPO = "https://github.com/mohammedhammoudeh8/is373-fixit-rag"
STRONG = 0.45
app = FastAPI(title="Fix-It Desk RAG")

CSS = """
:root{--ink:#0F2A44;--paper:#EEF2F6;--accent:#1B5FBF;--muted:#566B7F;--flag:#FFD84D;--ok:#1F7A4D;--warn:#9A6200;--bad:#C2362B}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:var(--paper);color:var(--ink);line-height:1.55}
header{background:var(--ink);color:#fff;padding:0 20px}header nav{max-width:920px;margin:0 auto;display:flex;gap:18px;align-items:center;min-height:56px;flex-wrap:wrap}
header a{color:#C9D7E4;text-decoration:none;font-weight:600;font-size:15px}header a:first-child{color:#fff;font-weight:800;margin-right:auto}
main{max-width:920px;margin:0 auto;padding:24px 20px 60px}h1{margin:.2em 0;letter-spacing:-.02em}h2{margin:28px 0 8px}.muted{color:var(--muted)}
.card{background:#fff;border:1px solid #D6E0E9;border-radius:12px;padding:18px;margin:14px 0}
.tag{display:inline-block;font-size:12.5px;font-weight:700;padding:3px 10px;border-radius:99px;background:#E1ECF8;color:var(--accent)}
.badge{display:inline-block;font-weight:800;padding:5px 12px;border-radius:8px;font-size:14px}
.b-ok{background:#DDF3E6;color:var(--ok)}.b-warn{background:#FFF1CC;color:var(--warn)}.b-bad{background:#FBE0DD;color:var(--bad)}
.warn{background:#FFF4E0;color:#8a5300}
input[type=text],textarea{width:100%;padding:12px;font-size:16px;border:1px solid #B9C7D4;border-radius:8px;font-family:inherit}
textarea{font-family:ui-monospace,Consolas,monospace;font-size:14px;min-height:300px}
button,.btn{display:inline-block;margin-top:10px;background:var(--ink);color:#fff;border:0;border-radius:8px;padding:11px 18px;font-size:16px;font-weight:700;cursor:pointer;text-decoration:none}
.btn.alt{background:#fff;color:var(--ink);border:1.5px solid var(--ink)}.btn.flag{background:var(--flag);color:var(--ink)}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}.chips a{background:#fff;border:1px solid #C9D5DF;border-radius:99px;padding:6px 12px;text-decoration:none;color:var(--ink);font-size:14.5px}
.chips a:hover{border-color:var(--ink)}
.answer{font-size:17px;white-space:pre-line;margin:0}.answer a.cite{font-weight:800;text-decoration:none;background:#E1ECF8;border-radius:5px;padding:0 5px;font-size:.85em}
.src{display:flex;gap:12px}.src .n{flex:none;width:30px;height:30px;border-radius:50%;background:var(--ink);color:#fff;font-weight:800;display:grid;place-items:center}
pre{white-space:pre-wrap;background:#0f1d2b;color:#e6eef6;padding:14px;border-radius:8px;overflow-x:auto;font-size:13px}
.steps{white-space:pre-line}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #e1e8ee;vertical-align:top;font-size:15px}a{color:var(--accent)}
.big{font-size:34px;font-weight:900;letter-spacing:-.02em}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media(max-width:640px){.grid{grid-template-columns:1fr}}
a:focus-visible,button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid var(--flag);outline-offset:2px}
"""

EXAMPLES = ["The printer says offline and nothing prints", "I can't get online at my desk",
            "Nobody can hear me on my Teams call", "I think I clicked a scam link",
            "VPN keeps failing when I work from home", "What's the guest Wi-Fi password?"]


def chunk_href(chunk_id: str) -> str:
    """Chunk IDs contain '#', which a browser would treat as a page fragment, so encode it (#2)."""
    return "/chunks/" + quote(chunk_id, safe="")


def page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)} · Fix-It Desk</title>
<style>{CSS}</style></head><body><header><nav><a href="/">Fix-It Desk</a><a href="/sources">Guides</a>
<a href="/eval">How well it works</a><a href="/import-record">Import record</a><a href="{REPO}">Code</a></nav></header>
<main>{body}</main></body></html>""")


def form(q: str = "", prev: str = "", label: str = "Describe your tech problem") -> str:
    hidden = f'<input type="hidden" name="prev" value="{escape(prev)}">' if prev else ""
    return f"""<form method="post" action="/ask"><label for="q"><strong>{label}</strong></label>
<input id="q" name="question" type="text" required maxlength="300" value="{escape(q)}"
placeholder="e.g. The printer says offline and nothing prints">{hidden}<button type="submit">Ask Fix-It Desk</button></form>"""


def confidence(passages: list[dict]) -> tuple[str, str]:
    if not passages:
        return "b-bad", "Not covered by any guide"
    guides = len({p["source_id"] for p in passages})
    n = f"{guides} guide{'s' if guides > 1 else ''}"
    if passages[0]["score"] >= STRONG:
        return "b-ok", f"Strong match · answered from {n}"
    return "b-warn", f"Partial match · answered from {n}, double-check the steps"


def link_citations(answer: str, passages: list[dict]) -> str:
    """Turn [1], [2] in the model's answer into links to the exact stored passage."""
    def sub(m):
        i = int(m.group(1))
        if 1 <= i <= len(passages):
            p = passages[i - 1]
            return f'<a class="cite" href="{chunk_href(p["chunk_id"])}" title="{escape(p["chunk_id"])}">[{i}]</a>'
        return m.group(0)
    return re.sub(r"\[(\d)\]", sub, escape(answer))


def ticket_href(question: str, prev: str, passages: list[dict]) -> str:
    return "/ticket?" + urlencode({"q": question, "prev": prev,
                                   "chunks": ",".join(p["chunk_id"] for p in passages)})


@app.get("/", response_class=HTMLResponse)
def home():
    with connect(DB) as conn:
        n = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
    chips = "".join(f'<a href="/ask?{urlencode({"question": e})}">{escape(e)}</a>' for e in EXAMPLES)
    return page("Ask", f"""<span class="tag">IS373 · retrieval-augmented help desk</span>
<h1>Something broke? Ask Fix-It Desk.</h1>
<p class="muted">Answers come only from {n} troubleshooting guides I wrote. Every step links to the passage it came from.
If no guide covers your question, it says so. If the steps don't fix it, it drafts an IT ticket for you.</p>
<div class="card">{form()}<div class="chips">{chips}</div></div>""")


def _answer_page(question: str, prev: str) -> HTMLResponse:
    question = question.strip()[:300]
    prev = prev.strip()[:600]
    # A follow-up like "that didn't work" only makes sense with the earlier question.
    passages = retrieve(DB, f"{question} {prev}" if prev else question)
    if passages:
        result = generate(question, passages, history=f"User asked: {prev}" if prev else None)
    else:
        result = {"answer": "I don't have a guide that covers that. Please contact IT.",
                  "model": "none (no passage passed the retrieval checks, so the model was not called)",
                  "error": None}
    cls, label = confidence(passages)
    if result["error"]:
        answer = f'<div class="card warn"><strong>Generation unavailable:</strong> {escape(result["error"])}. The passages below are still the real retrieval result.</div>'
    else:
        answer = f'<div class="card"><p class="answer">{link_citations(result["answer"], passages)}</p><p class="muted" style="font-size:13px;margin:10px 0 0">Model: {escape(str(result["model"]))}</p></div>'
    sources = "".join(
        f"""<div class="card src"><span class="n">{i}</span><div><strong><a href="{chunk_href(p['chunk_id'])}">{escape(p['title'])}: {escape(p['heading'])}</a></strong>
<div class="muted" style="font-size:14px">{escape(p['chunk_id'])} · score {p['score']} · matched {escape(', '.join(p['matched']))}</div>
<p class="steps">{escape(p['text'])}</p></div></div>""" for i, p in enumerate(passages, 1)
    ) or '<p class="card">No passage passed the retrieval checks.</p>'
    thread = f"{prev} / {question}" if prev else question
    convo = f'<p class="muted">Following up on: "{escape(prev)}"</p>' if prev else ""
    return page("Answer", f"""{convo}<h1 style="font-size:26px">{escape(question)}</h1>
<span class="badge {cls}">{escape(label)}</span>{answer}
<div class="card">{form(prev=thread, label="Didn't fix it? Ask a follow-up")}
<a class="btn flag" href="{ticket_href(question, prev, passages)}">Still stuck? Draft an IT ticket</a>
<a class="btn alt" href="/">New question</a></div>
<h2>Sources used</h2>{sources}""")


@app.post("/ask", response_class=HTMLResponse)
def ask(question: str = Form(...), prev: str = Form("")):
    return _answer_page(question, prev)


@app.get("/ask", response_class=HTMLResponse)
def ask_get(question: str = "", prev: str = ""):
    if not question.strip():
        return home()
    return _answer_page(question, prev)


@app.get("/api/ask")
def api_ask(q: str, prev: str = ""):
    passages = retrieve(DB, f"{q} {prev}" if prev else q)
    return {"question": q, "passages": passages, "confidence": confidence(passages)[1],
            "generation": generate(q, passages, history=prev or None) if passages else None}


URGENT = re.compile(r"clicked|password.*(typed|entered)|scam|phish|burn|smoke|swollen|everyone|nobody can|whole office", re.I)


@app.get("/ticket", response_class=HTMLResponse)
def ticket(q: str = "", prev: str = "", chunks: str = ""):
    """Draft a help desk ticket from the conversation. Nothing is stored or sent."""
    ids = [c for c in chunks.split(",") if c][:6]
    with connect(DB) as conn:
        rows = [conn.execute("SELECT c.chunk_id, c.heading, s.title, s.source_id FROM chunks c "
                             "JOIN sources s USING (source_id) WHERE c.chunk_id=?", (i,)).fetchone() for i in ids]
    rows = [r for r in rows if r]
    category = rows[0]["title"] if rows else "General / not covered by a guide"
    words = f"{prev} {q}"
    priority = "High: possible security issue or affects more than one person" if URGENT.search(words) else "Normal"
    tried = "\n".join(f"- {r['title']}: \"{r['heading']}\"" for r in rows
                       if r["heading"] in ("Steps", "Try this first")) or "- Nothing yet: no guide's steps matched this."
    checked = ", ".join(r["chunk_id"] for r in rows) or "none"
    problem = f"{prev}\nFollow-up: {q}" if prev else q
    draft = f"""Summary: {q[:90]}
Category: {category}
Priority: {priority}

What's happening (in my words):
{problem}

What I already tried from Fix-It Desk:
{tried}
Guide passages checked: {checked}

Device / app: (fill in, e.g. Windows laptop, Outlook)
When it started: (fill in)
Best way to reach me: (fill in)"""
    return page("Draft ticket", f"""<h1>Draft IT ticket</h1>
<p class="muted">Fix-It Desk filled this in from your question and the guides you already went through, so IT doesn't have
to ask what you tried. Fill in the last three lines, then copy it into your company's help desk.
Nothing here is saved or sent anywhere.</p>
<div class="card"><label for="t"><strong>Ticket</strong></label><textarea id="t">{escape(draft)}</textarea>
<button type="button" id="copy">Copy ticket</button> <span id="done" class="muted" role="status"></span></div>
<script>document.getElementById('copy').onclick=async()=>{{const t=document.getElementById('t');
try{{await navigator.clipboard.writeText(t.value);document.getElementById('done').textContent='Copied.'}}
catch(e){{t.select();document.getElementById('done').textContent='Press Ctrl+C to copy.'}}}}</script>""")


@app.get("/eval", response_class=HTMLResponse)
def eval_page():
    """Run the test questions against a fresh import of the guides and show the scores."""
    from eval.run import HELDOUT, evaluate  # imported here so the app runs without eval/ too
    base = json.loads((ROOT / "eval" / "baseline.json").read_text())
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "eval.sqlite3"
        import_guides(ROOT / "guides", db)
        tune, held = evaluate(db), evaluate(db, HELDOUT)

    def pct(x):
        return f"{round(x * 100)}%"

    def row(name, key):
        return (f"<tr><td>{name}</td><td>{pct(base['tuning'][key])}</td><td><b>{pct(tune[key])}</b></td>"
                f"<td>{pct(base['heldout'][key])}</td><td><b>{pct(held[key])}</b></td></tr>")

    def detail(rows):
        out = ""
        for r in rows:
            ok = r["hit1"] or r["abstained"]
            out += (f"<tr><td>{'✅' if ok else '❌'}</td><td>{escape(r['q'])}</td>"
                    f"<td>{escape(r['expected'] or 'no guide')}</td><td>{escape(', '.join(r['got']) or 'nothing')}</td></tr>")
        return out
    return page("How well it works", f"""<h1>How well retrieval works</h1>
<p class="muted">Every time this page loads, it imports the guides into a scratch database and asks {tune['answerable'] + tune['unanswerable']}
test questions plus {held['answerable'] + held['unanswerable']} held-out ones. Current method: {escape(VERSION)}.</p>
<div class="grid">
<div class="card"><div class="big">{pct(held['hit_at_1'])}</div>right guide first, on questions it was never tuned on</div>
<div class="card"><div class="big">{pct(held['abstain_rate'])}</div>of off-topic held-out questions correctly get "no guide" (was {pct(base['heldout']['abstain_rate'])})</div>
<div class="card"><div class="big">{pct(tune['hit_at_1'])}</div>right guide first on the tuning set (was {pct(base['tuning']['hit_at_1'])})</div>
</div>
<div class="card"><table><tr><th>Measure</th><th>Tuning, before</th><th>Tuning, now</th><th>Held-out, before</th><th>Held-out, now</th></tr>
{row("Right guide is the top result (hit@1)", "hit_at_1")}{row("Right guide in the top 3 (hit@3)", "hit_at_3")}
{row("Off-topic question gets no guide", "abstain_rate")}</table>
<p class="muted" style="font-size:14px">"Before" is the original TF-IDF search run on the same 15 guides. The tuning set was used to build the
synonym list and thresholds, so its score is flattering. The held-out questions were written afterwards and never used for tuning.</p></div>
<h2>Held-out questions</h2><div class="card"><table><tr><th></th><th>Question</th><th>Expected</th><th>Got</th></tr>{detail(held['rows'])}</table></div>
<h2>Tuning questions</h2><div class="card"><table><tr><th></th><th>Question</th><th>Expected</th><th>Got</th></tr>{detail(tune['rows'])}</table></div>""")


@app.get("/sources", response_class=HTMLResponse)
def sources():
    with connect(DB) as conn:
        rows = conn.execute(
            "SELECT s.source_id, s.title, s.version, s.author, s.imported_at, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.source_id=s.source_id) n FROM sources s ORDER BY s.source_id").fetchall()
    trs = "".join(f"<tr><td><a href='/sources/{escape(r['source_id'])}'>{escape(r['source_id'])}</a></td>"
                  f"<td>{escape(r['title'])}</td><td>v{escape(r['version'])}</td><td>{r['n']}</td>"
                  f"<td>{escape(r['imported_at'])}</td></tr>" for r in rows)
    return page("Guides", f"""<h1>Imported guides</h1><p class="muted">{len(rows)} synthetic guides written by Mohamad Hammoudeh for IS373,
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
        idf = json.loads(conn.execute("SELECT v FROM meta WHERE k='idf'").fetchone()["v"])
        avgdl = json.loads(conn.execute("SELECT v FROM meta WHERE k='avgdl'").fetchone()["v"])
    if c is None:
        raise HTTPException(404)
    stored = json.loads(c["vector"])
    top = sorted(term_weights(stored, idf, avgdl).items(), key=lambda kv: kv[1], reverse=True)[:12]
    shown = {"chunk_id": c["chunk_id"], "source_id": c["source_id"], "heading": c["heading"],
             "text": c["text"], "term_count": stored["len"],
             "top_bm25_term_weights": {t: round(w, 3) for t, w in top}}
    return page(c["chunk_id"], f"""<h1>Stored chunk</h1><p class="muted">Exactly what the import saved in SQLite,
with the 12 words that weigh most for this passage in BM25 search.</p><pre>{escape(json.dumps(shown, indent=2))}</pre>
<p><a href="/sources/{escape(c['source_id'])}">Open the full source guide</a></p>""")


@app.get("/import-record", response_class=HTMLResponse)
def import_record():
    with connect(DB) as conn:
        row = conn.execute("SELECT v FROM meta WHERE k='import_record'").fetchone()
    body = escape(json.dumps(json.loads(row["v"]), indent=2)) if row else "Not imported yet."
    return page("Import record", f"<h1>Import record</h1><p class='muted'>Written by the trusted command <code>python -m app.importer</code>.</p><pre>{body}</pre>")


@app.get("/health")
def health():
    return JSONResponse({"ok": True})
