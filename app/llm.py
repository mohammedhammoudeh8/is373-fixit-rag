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


def generate(question: str, passages: list[dict], history: str | None = None) -> dict:
    key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
    base = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    if not key:
        return {"answer": None, "model": None, "error": "LLM_API_KEY not set on the server"}
    context = "\n\n".join(
        f"[{i}] ({p['title']} / {p['heading']})\n{p['text']}" for i, p in enumerate(passages, 1)
    ) or "(no passages found)"
    earlier = (f"Earlier in this conversation:\n{history}\n\nIf the user says a step didn't work, don't repeat it. "
               "Give the next steps from the passages, then tell them when to contact IT.\n\n") if history else ""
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
