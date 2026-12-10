"""Generate an answer from retrieved passages only.

Uses any OpenAI-compatible chat API. Default: Google Gemini (free tier).
Set LLM_API_KEY, and optionally LLM_BASE_URL and LLM_MODEL, in the server's .env.
"""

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
