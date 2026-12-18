"""Talk to the language model: grounded one-shot answers, the full chatbot, and ticket drafts.

Uses any OpenAI-compatible chat API. Default: Google Gemini (free tier).
Set LLM_API_KEY, and optionally LLM_BASE_URL and LLM_MODEL, in the server's .env.
"""

import json
import os

import httpx

SYSTEM = (
    "You are Fix-It Desk, a calm IT helper for small-business employees. "
    "Answer ONLY from the numbered guide passages provided. Keep it short: a one-line "
    "summary, then numbered steps. After every step or fact, cite the passage number it "
    "came from in square brackets, like [1] or [2]. If the passages don't answer the "
    "question, say you don't have a guide for that and suggest contacting IT. Never invent "
    "passwords, settings or facts that are not in the passages. If this is a follow-up and "
    "the earlier steps didn't work, don't repeat them: give the remaining steps, then say "
    "when to contact IT."
)


TICKET_SYSTEM = (
    "You write IT help desk tickets for employees. Use ONLY the conversation and guide passages given. "
    "Output plain text with exactly these lines and sections:\n"
    "Summary: <one line, under 90 characters>\n"
    "Category: <the matching guide title, or General>\n"
    "Priority: <Low, Normal or High> - <short reason>\n\n"
    "What's happening:\n<2-4 sentences in first person, from the user's own words>\n\n"
    "What I already tried:\n- <each step the assistant suggested that the user said didn't work; if none, say so>\n\n"
    "Guides checked: <guide IDs>\n\n"
    "Details IT will need:\n- Device / app: (fill in)\n- When it started: (fill in)\n- Best way to reach me: (fill in)\n"
    "Rules: High priority only for security problems (clicked a link, entered a password, unknown sign-in), "
    "anything affecting several people, or hardware that is burning, swollen or wet. Never invent device names, "
    "error codes, dates or names. Leave '(fill in)' where you don't know."
)


def _chat(system: str, user: str, max_tokens: int = 800) -> dict:
    key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
    base = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    if not key:
        return {"text": None, "model": None, "error": "LLM_API_KEY not set on the server"}
    try:
        resp = httpx.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "temperature": 0.2, "max_tokens": max_tokens,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]},
                          timeout=30)
    except httpx.HTTPError as e:
        return {"text": None, "model": model, "error": f"could not reach the model API ({type(e).__name__})"}
    if resp.status_code != 200:
        return {"text": None, "model": model, "error": f"model API returned {resp.status_code}: {resp.text[:200]}"}
    return {"text": resp.json()["choices"][0]["message"]["content"], "model": model, "error": None}


def write_ticket(conversation: str, passages: list[dict]) -> dict:
    """Draft an IT ticket from the chat. Returns {text, model, error}."""
    guides = "\n".join(f"- {p['chunk_id']} ({p['title']} / {p['heading']})" for p in passages) or "(none)"
    return _chat(TICKET_SYSTEM, f"Conversation:\n{conversation}\n\nGuide passages that were used:\n{guides}", 600)


def generate(question: str, passages: list[dict], history: str | None = None) -> dict:
    key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
    base = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    if not key:
        return {"answer": None, "model": None, "error": "LLM_API_KEY not set on the server"}
    context = "\n\n".join(
        f"[{i}] ({p['title']} / {p['heading']})\n{p['text']}" for i, p in enumerate(passages, 1)
    ) or "(no passages found)"
    earlier = (f"Earlier in this conversation:\n{history}\n\nA short reply like 'that didn\'t work' is about the earlier "
               "problem, and the passages below are for that problem, so answer it. Don't repeat steps already "
               "given: give the next steps from the passages, then tell them when to contact IT and that they "
               "can draft a ticket with the button below.\n\n") if history else ""
    try:
        resp = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 800,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"{earlier}Passages:\n{context}\n\nQuestion: {question}"},
                ],
            },
            timeout=30,
        )
    except httpx.HTTPError as e:
        return {"answer": None, "model": model, "error": f"could not reach the model API ({type(e).__name__})"}
    if resp.status_code != 200:
        return {"answer": None, "model": model, "error": f"model API returned {resp.status_code}: {resp.text[:200]}"}
    return {"answer": resp.json()["choices"][0]["message"]["content"], "model": model, "error": None}


CHAT_SYSTEM = (
    "You are Fix-It Desk, a friendly, patient IT support assistant for employees at a small business. "
    "Talk like a helpful coworker from the help desk: plain words, no jargon unless the user uses it. "
    "If the user attaches a screenshot, read it carefully: quote the exact error text you see, then help. "
    "You can have a normal back-and-forth conversation, answer general tech questions from your own knowledge, "
    "explain things, and ask a short clarifying question when you need more detail (which device, what error, "
    "what they already tried).\n\n"
    "Each user message may come with numbered passages from the company's own troubleshooting guides. "
    "When a passage covers what the user needs, base your answer on it and cite it after each step or fact, "
    "like [1] or [2]. Only cite a number for content that really comes from that passage. "
    "When no passage fits, you may still help from general IT knowledge, but don't cite anything, and start "
    "that part with 'General tip (not from your company's guides):'.\n\n"
    "Never make up company-specific information: passwords, Wi-Fi names, phone numbers, people, policies, "
    "approvals, account details or anything that only the company's IT team would know. For those, say you "
    "don't have that information and that IT can help. Never ask for or repeat passwords or one-time codes. "
    "If something sounds like a security incident (they clicked a suspicious link, entered a password on a "
    "strange page, approved a sign-in they didn't start), tell them to report it to IT right away. If hardware "
    "is smoking, swollen, wet or burning, tell them to stop using and unplug it.\n\n"
    "When a fix didn't work, don't repeat steps already tried; move to the next ones. After a couple of failed "
    "attempts, suggest contacting IT and mention the 'Draft an IT ticket' button. Use short paragraphs and "
    "numbered steps. Use **bold** sparingly. Keep replies under about 200 words unless the user asks for more."
)


def user_content(text: str, images=()):
    """A user turn: plain text, or text plus screenshots (OpenAI-style image parts)."""
    if not images:
        return text
    return [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": u}} for u in images]


def chat_messages(history: list[dict], message: str, passages: list[dict], images=()) -> list[dict]:
    """System prompt + the whole conversation as real turns + this message with any guide passages."""
    msgs = [{"role": "system", "content": CHAT_SYSTEM}]
    for h in history[-20:]:
        role = "user" if h.get("role") == "user" else "assistant"
        msgs.append({"role": role, "content": str(h.get("content", ""))[:2000]})
    if passages:
        block = "\n\n".join(f"[{i}] ({p['title']} / {p['heading']})\n{p['text']}" for i, p in enumerate(passages, 1))
        ctx = f"Company guide passages that may help (cite by number only if you use them):\n{block}"
    else:
        ctx = "No company guide passage matched this message. Answer from general knowledge if it's safe to, or say you don't know."
    msgs.append({"role": "user", "content": user_content(f"{message}\n\n---\n{ctx}", images)})
    return msgs


def _config():
    return (os.environ.get("LLM_API_KEY"), os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite"),
            os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"))


def chat_reply(messages: list[dict]) -> dict:
    """One full reply. Returns {text, model, error}."""
    key, model, base = _config()
    if not key:
        return {"text": None, "model": None, "error": "LLM_API_KEY not set on the server"}
    try:
        resp = httpx.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "temperature": 0.4, "max_tokens": 900, "messages": messages},
                          timeout=45)
    except httpx.HTTPError as e:
        return {"text": None, "model": model, "error": f"could not reach the model API ({type(e).__name__})"}
    if resp.status_code != 200:
        return {"text": None, "model": model, "error": f"model API returned {resp.status_code}: {resp.text[:200]}"}
    return {"text": resp.json()["choices"][0]["message"]["content"], "model": model, "error": None}


def chat_stream(messages: list[dict]):
    """Yield ("delta", text) pieces as the model writes, then ("done", model) or ("error", message)."""
    key, model, base = _config()
    if not key:
        yield "error", "LLM_API_KEY not set on the server"
        return
    try:
        with httpx.stream("POST", f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "temperature": 0.4, "max_tokens": 900, "stream": True,
                                "messages": messages}, timeout=60) as resp:
            if resp.status_code != 200:
                yield "error", f"model API returned {resp.status_code}"
                return
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    piece = json.loads(data)["choices"][0]["delta"].get("content")
                except (ValueError, KeyError, IndexError):
                    continue
                if piece:
                    yield "delta", piece
    except httpx.HTTPError as e:
        yield "error", f"could not reach the model API ({type(e).__name__})"
        return
    yield "done", model

