# Fix-It Desk RAG · IS373

**2. Individual RAG app + technical research** · Mohamad Hammoudeh · Checked Release (Dec 3, 2026) · **v2 upgrade (Dec 10, 2026)**

**Live app:** https://fixit.mohammedhammoudeh.duckdns.org (on my DigitalOcean droplet behind Traefik/HTTPS)
**Plan/research record:** https://mohammedhammoudeh8.github.io/is373-rag-research/

> Note: NJIT campus Wi-Fi resets connections to my droplet. Off campus or on mobile data the app loads normally.

## What it does

A small-business employee describes a tech problem. The app retrieves the best-matching passages from fifteen troubleshooting guides I wrote, sends **only those passages** to a language model, and shows the passages and the generated answer side by side. If no passage passes the score threshold, the model is not called and the app says it has no guide for that.

| Walkthrough | Where |
| --- | --- |
| Imported sources (5 synthetic guides, permitted) | [`guides/`](guides/) · live: `/sources` |
| Import record (IDs, versions, sha256, chunk counts) | live: `/import-record` · written by `python -m app.importer` |
| One stored piece (chunk + its vector) | live: `/chunks/FD-PRINT-01#steps` |
| Passage found + generated answer | live: ask "The printer says offline and nothing prints" |
| Actual checks | [`tests/test_rag.py`](tests/test_rag.py) · [Check workflow runs](../../actions) |

## Polish: voice, dark mode, feedback (Dec 18)

- **Voice input:** a mic button uses the browser's built-in speech recognition (Chrome, Edge, Safari) and types as you talk. It's hidden in browsers that don't support it. The audio is handled by the browser, not by this server.
- **Dark mode:** follows the system setting, with a Light / System / Dark switch in the sidebar (saved in the browser).
- **👍 / 👎 on answers:** a thumbs down asks what went wrong (didn't fix it, wrong or outdated, hard to follow, didn't answer). Feedback is stored anonymously in its own SQLite table (no IP or browser details) and survives re-imports. Read it on the server with `docker compose exec fixit python -m app.feedback`. Code: `app/feedback.py`, tests in `tests/test_agent.py`.

## Screenshot upload (Dec 18)

Attach up to 3 screenshots per message with the paperclip, Ctrl+V, or drag-and-drop. The browser shrinks them (max 1600px JPEG) before sending, the model reads the error text off the image, and the agent searches the guides or the web using that exact text. The server only accepts PNG/JPEG/WebP data URLs under ~3 MB each, passes them to the model for that one turn, and never writes them to disk (`clean_images` in `app/main.py`; tests in `tests/test_agent.py`). The prompt tells the model not to repeat passwords or codes it sees in a screenshot.

## v4: an agent that searches beyond the guides (Dec 18)

Fix-It Desk now decides for itself where to look, like a real help desk tech would (`app/agent.py`).

| Tool | What it does | Where |
| --- | --- | --- |
| `search_guides` | BM25 search over the 15 company guides; used first for everyday workplace problems | `app/rag.py` |
| `web_search` | Searches the web for anything the guides don't cover: specific apps, error codes, outages, general tech. Uses Tavily if `TAVILY_API_KEY` is set, otherwise Gemini's Google Search grounding with the same key | `app/web.py` |
| `read_page` | Reads one public web page when a snippet isn't enough | `app/web.py` |

- The model calls tools through OpenAI-style function calling, up to 5 rounds, then must answer.
- Every guide passage and web page becomes a numbered source for that turn; answers cite them, and replies are labelled *From your company's guides*, *From the web*, both, or *General knowledge, no sources cited*.
- The chat shows each step live ("Searching the web for...", "Reading support.microsoft.com"), and web sources open in the side panel with a link to the page.
- **Safety:** web text is passed to the model inside `<untrusted>` tags and the system prompt forbids following instructions in it (prompt-injection defence). `read_page` only fetches public http(s) addresses, resolves the hostname and refuses private, loopback and cloud-metadata IPs, re-checks every redirect, and caps size and time (SSRF defence). Tests: `tests/test_agent.py`.
- If the model can't use tools or the API fails on the first call, it falls back to the guides-only chat. `AGENT_MODE=off` turns the agent off.
- The retrieval evaluation (`/eval`) still measures only the guide search; web answers aren't covered by it.

## v3: full chatbot (Dec 17)

The home page is now a full conversational assistant, like ChatGPT or Claude, instead of a one-question form.

- **Whole conversation goes to the model** as real turns (`app/llm.py: chat_messages`), so you can talk back and forth, ask follow-ups, or change topics.
- **Retrieval still runs on every message.** Matching guide passages are attached to that turn. When the model uses one it cites it as [1], [2], linked to the stored chunk, and the reply is labelled *From your company's guides*.
- **When no guide matches**, it can still help from general IT knowledge, but it starts with "General tip (not from your company's guides)", cites nothing, and is labelled *General knowledge, not from a company guide*. It's told never to invent company-specific facts (passwords, Wi-Fi names, people, policies).
- **Chat-app layout:** saved chats in a sidebar, the message box starts centered and docks to the bottom once you start, citations and source chips open the exact passage in a side panel without leaving the chat, the AI ticket is written in that panel too, plus Stop, Retry and Copy. Page template: `app/templates/chat.html`.
- **Streams the reply as it's written** (`POST /api/chat/stream`, server-sent events), renders markdown (marked + DOMPurify, served locally from `app/static/`), keeps the conversation after a refresh, and has New chat, Copy, That didn't work and Draft an IT ticket.
- Fixed while testing: an unrelated question after a printer chat ("RAM vs storage") was pulled back to the printer guide. Now a message with its own specific words and no matching guide is treated as a new topic.

## v2 upgrade (Dec 10)

| Added | What it does | Where |
| --- | --- | --- |
| 10 more guides (15 total, 60 chunks) | VPN, two-step sign-in, Teams calls, OneDrive, phishing, new laptop, monitors/docks, installing apps, sound, crashes | [`guides/`](guides/) |
| BM25 + IT synonym list | Replaces TF-IDF cosine. "Can't get online" also searches wifi/internet/network; "mic" finds microphone | [`app/rag.py`](app/rag.py) |
| Stricter "no guide" rule | A match must include a *specific* word (not "office", "time"), and a match on one word must be strong | [`app/rag.py`](app/rag.py) |
| Numbered citations | The answer says "Restart the printer [1]" and [1] links to the exact stored passage | ask anything on the live app |
| Confidence label | Strong match / Partial match / Not covered by any guide | answer page |
| Chat conversation | The home page is a chat. Reply "that didn't work" and it keeps the conversation, pulls that guide's remaining steps and when-to-escalate section, and the model skips what you already tried. Buttons: That fixed it / That didn't work / Draft an IT ticket | `/` · `POST /api/chat` |
| AI-written IT ticket | Gemini writes the ticket from the whole chat: summary, category, priority with a reason (High only for security, outages or unsafe hardware), what happened, what was already tried, guides checked, and blanks for details it must not invent. Falls back to a template if the model is down. Nothing is stored or sent | `/ticket` · `POST /api/ticket` |
| Evaluation page | 42 tuning + 18 held-out questions, scored live against the old method | `/eval` · `python -m eval.run` |

**Results** (same 15 guides, old method vs new):

| | Tuning set, before → now | Held-out set, before → now |
| --- | --- | --- |
| Right guide first (hit@1) | 89% → 100% | 80% → 80% |
| Off-topic question gets "no guide" | 29% → 100% | 0% → 67% |

The tuning set was used to build the synonym list and thresholds, so 100% is flattering. The held-out questions were written afterwards and never used for tuning: there the real gain is in refusing off-topic questions, not in finding the right guide. Remaining misses are listed on `/eval` (e.g. "wifi keeps dropping" goes to the printer guide; "request a new desk chair" isn't refused).

## How it works

```text
guides/*.md (front matter: id, title, version, author)
  → python -m app.importer   (trusted command; re-import replaces, never duplicates)
  → chunk by heading: Symptoms / Try this first / Steps / When to contact IT  (15 guides → 60 chunks)
  → term counts + length per chunk, stored in SQLite with source ID + heading (v1 stored TF-IDF vectors)
  → question + IT synonyms → BM25 → top 3 chunks that pass the score and specific-word checks
  → Google Gemini chat completion (gemini-3.5-flash-lite, OpenAI-compatible API) with ONLY those chunks + "answer only from these, cite them, else say you don't know"
  → page shows passages (with scores and links) and the answer
```

## Checked Release (Dec 3) · where each result came from

| Label | What | Where |
| --- | --- | --- |
| **[LOCAL]** | Tests run on a development machine: 8 pass, 1 expected failure (synonym limit) | `python -m pytest -v -rx` |
| **[CI]** | Same tests + importer count + Docker build on every push | [Check workflow runs](../../actions) |
| **[HOSTED]** | Restart persistence, supported / partly unsupported questions, citation check, repeat import, permissions over the public URL | [`checks-hosted.txt`](checks-hosted.txt), produced by [`scripts/hosted-check.sh`](scripts/hosted-check.sh) on the droplet |

Permission model: the public site is read-only (no import/write routes; [`tests/test_permissions.py`](tests/test_permissions.py)). Importing is only possible from the server shell, which needs my SSH key (key-only login, root and password SSH disabled) and Docker access.

**Version:** see the commit hash at the top of `checks-hosted.txt`; the server runs whatever `git pull` + `docker compose up -d --build` deployed.

## Setup (from scratch on a server with Traefik)

```bash
git clone https://github.com/mohammedhammoudeh8/is373-fixit-rag.git ~/fixit && cd ~/fixit
cp .env.example .env && nano .env          # add LLM_API_KEY (Google AI Studio)
docker compose up -d --build               # re-imports the guides on every start, serves on fixit.<domain>
bash scripts/hosted-check.sh | tee checks-hosted.txt
```

## Changed from the Plan (and why)

| Plan said | Build does | Reason |
| --- | --- | --- |
| Neural embeddings (small embedding model) | **TF-IDF term vectors** | 1 GB droplet RAM and the Build deadline. TF-IDF needs no model download. The trade-off showed up in testing (see below). |
| gpt-oss-20b on Groq | Gemini 2.5 Flash via Google's free tier (`LLM_MODEL`, `LLM_BASE_URL`) | Groq blocked new signups on Dec 1 (`signup_blocked`); the code works with any OpenAI-compatible API, so the provider can switch back with two env vars |
| Ask is members-only | Ask is public; import is the trusted server command | Kept Build small; members-only login is next |

## Checks

**Actually run** (`python -m pytest -v -rx`, also in GitHub Actions):

| Check | Result |
| --- | --- |
| Import creates 5 sources and 20 heading chunks | Pass |
| Re-importing does not duplicate chunks | Pass |
| "How do I reset my password?" → FD-PASS-01 | Pass |
| "My laptop won't see the office internet." → FD-WIFI-01 (paraphrase, no "Wi-Fi" in question) | Pass |
| "The printer says offline and nothing prints." → FD-PRINT-01 | Pass |
| Unrelated question ("best pizza place in Newark") → no passages, model not called | Pass |
| "When should I stop and call IT…?" → "When to contact IT" sections from several guides | **Fails (expected, recorded as xfail)**. The question says "call", the guides say "contact", so TF-IDF finds no overlap. This is the main limit of lexical vectors and the reason to move to neural embeddings. |

**Planned / checked by hand on the live app, not automated:**

- "What's the guest Wi-Fi password?" retrieves Wi-Fi passages (the words overlap), so the **model** has to refuse. Prompt tells it never to invent passwords; I check this by asking it live.
- API key never appears in the repo or page source (`.env` is git- and docker-ignored).

## Run it

```bash
pip install -r requirements.txt
python -m app.importer
LLM_API_KEY=... uvicorn app.main:app --reload
python -m pytest -v -rx
```

On the droplet: `cp .env.example .env` (add the key), then `docker compose up -d --build`. It joins the existing `hosting_default` Traefik network; other services are untouched.

## Help received and limits

Claude (AI) wrote most of the code, tests and the five guide drafts from my Plan, and I reviewed and deployed them. I chose the topic, sources and vector-first approach in the Plan. Limits: TF-IDF misses synonyms; five guides is a tiny corpus; answers depend on a free-tier model (Gemini; Google may use free-tier prompts to improve its products, so only synthetic guides are sent) and can still be wrong, so every answer shows its passages for checking.
