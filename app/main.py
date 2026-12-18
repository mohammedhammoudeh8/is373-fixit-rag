"""Fix-It Desk RAG: ask a question, get an answer with numbered citations to the guide
passages it used, follow up, or turn it into a drafted IT ticket."""

import json
import os
import re
import tempfile
from html import escape
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import Body, FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import agent, feedback
from app.llm import chat_messages, chat_reply, chat_stream, generate, write_ticket
from app.rag import VERSION, connect, import_guides, retrieve, term_weights

ROOT = Path(__file__).resolve().parent.parent
DB = Path(os.environ.get("APP_DB", ROOT / "data" / "fixit.sqlite3"))
REPO = "https://github.com/mohammedhammoudeh8/is373-fixit-rag"
STRONG = 0.45
app = FastAPI(title="Fix-It Desk RAG")
app.mount("/static", StaticFiles(directory=Path(__file__).resolve().parent / "static"), name="static")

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
.chat{max-width:780px;margin:0 auto;padding-bottom:150px}
.empty{text-align:center;padding:9vh 0 20px}.empty h1{font-size:34px}.empty .chips{justify-content:center}
.log{display:flex;flex-direction:column;gap:22px}
.row.me{display:flex;justify-content:flex-end}.row.me .bubble{background:#E1E9F1;border-radius:18px;padding:10px 16px;max-width:80%;white-space:pre-wrap}
.row.bot{display:flex;gap:12px}.av{flex:none;width:30px;height:30px;border-radius:8px;background:var(--ink);color:var(--flag);font-weight:900;font-size:12px;display:grid;place-items:center;margin-top:2px}
.row.bot .body{flex:1;min-width:0}.label{margin-bottom:6px}.label .badge{font-size:12.5px;padding:3px 9px}
.content{font-size:16.5px;line-height:1.65}.content p{margin:.4em 0}.content ol,.content ul{padding-left:1.4em;margin:.4em 0}.content li{margin:.2em 0}
.content code{background:#E6ECF2;padding:1px 5px;border-radius:4px;font-size:.92em}.content pre code{background:none;padding:0}
.content a.cite{display:inline-grid;place-items:center;min-width:19px;height:19px;padding:0 4px;border-radius:5px;background:#DCE8F7;color:var(--accent);font-size:12px;font-weight:800;text-decoration:none;vertical-align:2px;margin-left:2px}
.chip{background:#fff;border:1px solid #C9D5DF;border-radius:99px;padding:7px 13px;color:var(--ink);font-size:14.5px;font-weight:500;margin:0;cursor:pointer}
.chip:hover{border-color:var(--ink)}
details.srcs{margin-top:10px;font-size:14.5px}details.srcs summary{cursor:pointer;font-weight:700;color:var(--accent)}
.srcrow{display:flex;gap:10px;margin-top:10px}.srcrow .n{flex:none;width:22px;height:22px;border-radius:50%;background:var(--ink);color:#fff;font-weight:800;display:grid;place-items:center;font-size:12px}
.srcrow p{margin:4px 0 0}.small{font-size:13px}
.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.pill{margin:0;background:#fff;color:var(--ink);border:1px solid #B9C7D4;border-radius:99px;padding:5px 12px;font-size:13.5px;font-weight:600;cursor:pointer}
.pill:hover{border-color:var(--ink)}.pill.flag{background:var(--flag);border-color:var(--flag)}
.composer{position:fixed;left:0;right:0;bottom:0;background:linear-gradient(transparent,var(--paper) 28%);padding:20px 16px 10px}
.composer .box{max-width:780px;margin:0 auto;display:flex;gap:8px;align-items:flex-end;background:#fff;border:1px solid #B9C7D4;border-radius:22px;padding:8px 8px 8px 16px;box-shadow:0 10px 30px -18px rgba(15,42,68,.6)}
.composer textarea{border:0;min-height:0;resize:none;padding:8px 0;font:inherit;font-size:16px;background:transparent;outline:none}
.composer button#send{margin:0;border-radius:14px;padding:9px 16px}.composer button#send:disabled{opacity:.5}
.composer .box:focus-within{border-color:var(--ink);box-shadow:0 0 0 3px var(--flag)}
.composer textarea:focus-visible{outline:none}
.foot{max-width:780px;margin:6px auto 0;text-align:center;font-size:12.5px}.link{background:none;border:0;color:var(--accent);padding:0;margin:0 0 0 6px;font-size:12.5px;font-weight:700;cursor:pointer;text-decoration:underline}
.typing span{display:inline-block;width:8px;height:8px;margin:0 2px;border-radius:50%;background:#9AAABB;animation:blink 1s infinite}
.typing span:nth-child(2){animation-delay:.2s}.typing span:nth-child(3){animation-delay:.4s}
@keyframes blink{50%{opacity:.25}}@media(prefers-reduced-motion:reduce){.typing span{animation:none}}
.sr{position:absolute;left:-9999px}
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
<style>{CSS}</style></head><body><header><nav><a href="/">Fix-It Desk</a><a href="/">Chat</a><a href="/sources">Guides</a>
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


CARDS = [("Printer says offline", "The printer says offline and nothing prints"),
         ("Can't get online", "I can't get online at my desk"),
         ("No one can hear me on Teams", "Nobody can hear me on my Teams call"),
         ("I clicked a sketchy link", "I think I clicked a scam link and typed my password"),
         ("VPN won't connect", "VPN keeps failing when I work from home"),
         ("Laptop is really slow", "My laptop is super slow and keeps freezing")]
CHAT_TEMPLATE = (Path(__file__).resolve().parent / "templates" / "chat.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def home():
    with connect(DB) as conn:
        n = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
    cards = "".join(f'<button type="button" class="card" data-q="{escape(q)}"><b>{escape(t)}</b>{escape(q)}</button>'
                    for t, q in CARDS)
    return HTMLResponse(CHAT_TEMPLATE.replace("{N}", str(n)).replace("{CARDS}", cards))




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


FOLLOW_UP = re.compile(r"\b(didn'?t|did not|doesn'?t|does not|still|tried|same|nope|no luck|not work|"
                       r"isn'?t work|wasn'?t|nothing changed|no change|what else|what now|next)\b", re.I)


def _specific_words(text: str) -> set:
    from app.rag import GENERIC, tokens
    return {t for t in tokens(text) if t not in GENERIC} - {"tri", "tried", "work", "didnt", "still", "help", "else", "next"}


def _remaining_steps(source_id: str, score: float) -> list[dict]:
    """That guide's steps and when-to-escalate sections: what to try after the first suggestion failed."""
    order = {"Steps": 0, "When to contact IT": 1, "Try this first": 2}
    with connect(DB) as conn:
        rows = conn.execute("SELECT c.chunk_id, c.source_id, c.heading, c.text, s.title FROM chunks c "
                            "JOIN sources s USING (source_id) WHERE c.source_id=?", (source_id,)).fetchall()
    picked = sorted((r for r in rows if r["heading"] in order), key=lambda r: order[r["heading"]])
    return [{**dict(r), "score": score, "matched": ["(follow-up)"]} for r in picked]


def _chat_retrieve(message: str, earlier: list[str]) -> list[dict]:
    """A reply like "I tried that, it didn't work" is about the problem already being discussed,
    so stay on that guide. Anything else is searched on its own, as a new question."""
    if earlier and (FOLLOW_UP.search(message) and len(_specific_words(message)) <= 2
                    or not _specific_words(message)):
        topic = retrieve(DB, " ".join(earlier[-2:]))
        if topic:
            return _remaining_steps(topic[0]["source_id"], topic[0]["score"])
    alone = retrieve(DB, message)
    if alone or not earlier:
        return alone
    # A message with its own specific words and no guide is a new topic the guides don't cover;
    # don't drag the old guide back in. Only vague messages lean on the earlier conversation.
    if _specific_words(message):
        return []
    combined = retrieve(DB, " ".join([message] + earlier[-2:]))
    return _remaining_steps(combined[0]["source_id"], combined[0]["score"]) if combined else []


IMAGE_RE = re.compile(r"^data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)$")
MAX_IMAGES, MAX_IMAGE_BYTES = 3, 3_000_000


def clean_images(raw) -> list[str]:
    """Screenshots arrive as data URLs. Accept up to 3 PNG/JPEG/WebP images under ~3 MB each.
    They're only passed to the model for this turn; nothing is written to disk."""
    if not raw:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_IMAGES:
        raise HTTPException(400, f"attach at most {MAX_IMAGES} screenshots")
    out = []
    for item in raw:
        m = IMAGE_RE.match(str(item))
        if not m:
            raise HTTPException(400, "screenshots must be PNG, JPEG or WebP images")
        if len(m.group(2)) * 3 // 4 > MAX_IMAGE_BYTES:
            raise HTTPException(400, "that screenshot is too large")
        out.append(str(item))
    return out


def _chat_inputs(payload: dict):
    images = clean_images(payload.get("images"))
    message = str(payload.get("message", "")).strip()[:1500]
    if not message and images:
        message = "Here's a screenshot of the problem. What does it mean and how do I fix it?"
    history = [h for h in payload.get("history", []) if isinstance(h, dict)][-20:]
    if not message:
        raise HTTPException(400, "empty message")
    earlier = [str(h.get("content", ""))[:300] for h in history if h.get("role") == "user"]
    passages = _chat_retrieve(message[:300], earlier)
    return message, history, passages, images


def _passage_json(passages):
    return [{"n": i, "chunk_id": p["chunk_id"], "href": chunk_href(p["chunk_id"]), "title": p["title"],
             "heading": p["heading"], "text": p["text"], "score": p["score"]} for i, p in enumerate(passages, 1)]


def answer_label(text: str, passages: list[dict]) -> dict:
    """Tell the reader where the answer came from."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d)\]", text or "") if 1 <= int(n) <= len(passages)})
    if cited:
        guides = len({passages[n - 1]["source_id"] for n in cited})
        return {"cls": "b-ok", "label": f"From your company's guides ({guides} guide{'s' if guides > 1 else ''})"}
    return {"cls": "b-warn", "label": "General knowledge, not from a company guide"}


@app.post("/api/chat")
def api_chat(payload: dict = Body(...)):
    """Full chatbot turn. The whole conversation goes to the model; guide passages ride along when they match."""
    message, history, passages, images = _chat_inputs(payload)
    out = chat_reply(chat_messages(history, message, passages, images))
    if out["error"]:
        answer_html = f"Sorry, I can't reach the AI right now ({escape(out['error'])}). The matching guide passages are below."
        label = {"cls": "b-bad", "label": "AI unavailable"}
    else:
        answer_html, label = link_citations(out["text"], passages), answer_label(out["text"], passages)
    return {"answer": out["text"], "answer_html": answer_html, "confidence": label, "model": out["model"],
            "passages": _passage_json(passages)}


AGENT_ON = os.environ.get("AGENT_MODE", "on").lower() != "off"


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _plain_events(message, history, passages, images=()):
    """Guides-only chat (the v3 behaviour). Used when the agent is off or the model can't use tools."""
    for p in _passage_json(passages):
        yield _sse("source", {**p, "kind": "guide"})
    text = ""
    for kind, value in chat_stream(chat_messages(history, message, passages, images)):
        if kind == "delta":
            text += value
            yield _sse("delta", value)
        elif kind == "error":
            yield _sse("error", value)
            return
        else:
            lab = answer_label(text, passages)
            yield _sse("done", {"model": value, "label": {"cls": {"b-ok": "ok", "b-warn": "warn"}.get(lab["cls"], lab["cls"]),
                                                          "label": lab["label"]}})


@app.post("/api/chat/stream")
def api_chat_stream(payload: dict = Body(...)):
    """Streams one chat turn as server-sent events: step, source, delta, done (or error).

    With the agent on, the model chooses its own tools (guides, web search, reading pages)."""
    message, history, passages, images = _chat_inputs(payload)

    def events():
        if images:
            yield _sse("step", f"Looking at your screenshot{'s' if len(images) > 1 else ''}")
        if not AGENT_ON:
            yield from _plain_events(message, history, passages, images)
            return
        for kind, value in agent.run(message, history, lambda q: retrieve(DB, q), images):
            if kind == "fallback":
                yield _sse("step", "Answering from your guides only")
                yield from _plain_events(message, history, passages, images)
                return
            if kind == "done":
                yield _sse("done", {"model": value["model"], "label": value["label"]})
            else:
                yield _sse(kind, value)
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/feedback")
def api_feedback(payload: dict = Body(...)):
    """Thumbs up/down on an answer. Anonymous: no IP or browser details are stored."""
    try:
        feedback.record(DB, payload)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/ticket")
def api_ticket(payload: dict = Body(...)):
    """AI-written ticket from the chat. Nothing is stored or sent anywhere."""
    history = [h for h in payload.get("history", []) if isinstance(h, dict)][-12:]
    if not any(h.get("role") == "user" for h in history):
        raise HTTPException(400, "no conversation")
    ids = [str(c) for c in payload.get("chunks", [])][:8]
    with connect(DB) as conn:
        rows = [conn.execute("SELECT c.chunk_id, c.heading, s.title FROM chunks c JOIN sources s USING (source_id) "
                             "WHERE c.chunk_id=?", (i,)).fetchone() for i in ids]
    passages = [dict(r) for r in rows if r]
    convo = "\n".join(f"{'User' if h.get('role') == 'user' else 'Fix-It Desk'}: {str(h.get('content', ''))[:800]}"
                      for h in history)
    out = write_ticket(convo, passages)
    return {"ticket": out["text"], "model": out["model"], "error": out["error"]}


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
    first = prev.split(" / ")[0] if prev else q
    draft = f"""Summary: {first[:90]}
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
<p class="muted">Fix-It Desk writes this from your conversation and the guides you already went through, so IT doesn't have
to ask what you tried. Fill in the blanks, then copy it into your company's help desk.
Nothing here is saved or sent anywhere.</p>
<div class="card"><label for="t"><strong>Ticket</strong></label>
<p id="aistatus" class="muted" style="font-size:14px;margin:4px 0 8px" role="status">Basic draft. Writing a better one with AI...</p>
<textarea id="t">{escape(draft)}</textarea>
<button type="button" id="copy">Copy ticket</button> <span id="done" class="muted" role="status"></span></div>
<script>
(async()=>{{const st=document.getElementById('aistatus');let saved=null;
try{{saved=JSON.parse(sessionStorage.getItem('fixit-chat')||'null')}}catch(e){{}}
if(!saved||!saved.history||!saved.history.length){{st.textContent='Basic draft from your question. Ask in the chat first to get an AI-written ticket.';return}}
try{{const r=await fetch('/api/ticket',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(saved)}});
const d=await r.json();if(!r.ok||d.error||!d.ticket)throw new Error(d.error||r.status);
document.getElementById('t').value=d.ticket.trim();
st.textContent='Written by AI ('+d.model+') from your conversation. Check it and fill in the blanks before sending.'}}
catch(e){{st.textContent='AI drafting is unavailable right now, so this is the basic draft.'}}}})();
</script>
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
