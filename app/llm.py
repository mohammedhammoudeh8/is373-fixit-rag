"""Generate an answer from retrieved passages only.

Uses any OpenAI-compatible chat API. Default: Google Gemini (free tier).
Set LLM_API_KEY, and optionally LLM_BASE_URL and LLM_MODEL, in the server's .env.
"""

import os

import httpx

SYSTEM = (
    "You are Fix-It Desk, a calm IT helper for small-business employees. "
    "Answer ONLY from the guide passages provided. Keep it short and use plain steps. "
    "Cite passages like [FD-PRINT-01#steps]. If the passages do not contain the answer, "
    "say you don't have a guide for that and suggest contacting IT. Never invent "
    "passwords, settings or facts that are not in the passages."
)


def generate(question: str, passages: list[dict]) -> dict:
    key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
    base = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    if not key:
        return {"answer": None, "model": None, "error": "LLM_API_KEY not set on the server"}
    context = "\n\n".join(
        f"[{p['chunk_id']}] ({p['title']} / {p['heading']})\n{p['text']}" for p in passages
    ) or "(no passages found)"
    resp = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "temperature": 0.2,
            "max_tokens": 800,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
            ],
        },
        timeout=30,
    )
    if resp.status_code != 200:
        return {"answer": None, "model": model, "error": f"model API returned {resp.status_code}: {resp.text[:200]}"}
    return {"answer": resp.json()["choices"][0]["message"]["content"], "model": model, "error": None}
