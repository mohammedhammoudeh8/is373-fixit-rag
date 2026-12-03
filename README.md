# Fix-It Desk RAG · IS373

**2. Individual RAG app + technical research** · Mohamad Hammoudeh · Checked Release (Dec 3, 2026)

**Live app:** https://fixit.mohammedhammoudeh.duckdns.org (on my DigitalOcean droplet behind Traefik/HTTPS)
**Plan/research record:** https://mohammedhammoudeh8.github.io/is373-rag-research/

> Note: NJIT campus Wi-Fi resets connections to my droplet. Off campus or on mobile data the app loads normally.

## What it does

A small-business employee describes a tech problem. The app retrieves the best-matching passages from five troubleshooting guides I wrote, sends **only those passages** to a language model, and shows the passages and the generated answer side by side. If no passage passes the score threshold, the model is not called and the app says it has no guide for that.

| Walkthrough | Where |
| --- | --- |
| Imported sources (5 synthetic guides, permitted) | [`guides/`](guides/) · live: `/sources` |
| Import record (IDs, versions, sha256, chunk counts) | live: `/import-record` · written by `python -m app.importer` |
| One stored piece (chunk + its vector) | live: `/chunks/FD-PRINT-01#steps` |
| Passage found + generated answer | live: ask "The printer says offline and nothing prints" |
| Actual checks | [`tests/test_rag.py`](tests/test_rag.py) · [Check workflow runs](../../actions) |

## How it works

```text
guides/*.md (front matter: id, title, version, author)
  → python -m app.importer   (trusted command; re-import replaces, never duplicates)
  → chunk by heading: Symptoms / Try this first / Steps / When to contact IT  (5 guides → 20 chunks)
  → TF-IDF term vector per chunk, stored in SQLite with source ID + heading
  → question → TF-IDF vector → cosine similarity → top 3 chunks above 0.08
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
docker compose up -d --build               # imports guides on first start (empty volume), serves on fixit.<domain>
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
