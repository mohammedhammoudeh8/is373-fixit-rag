"""Web tools for the Fix-It Desk agent: search the web, and read one public page safely.

Search providers (picked automatically):
  - Tavily, if TAVILY_API_KEY is set (free tier, built for AI agents).
  - Otherwise Gemini's built-in Google Search grounding, using the same LLM_API_KEY.

Reading a page is the risky part: the URL comes from the model (and indirectly from
web pages), so a malicious page could try to make the server fetch internal
addresses (SSRF). fetch_page only allows http(s) URLs whose hostname resolves to
public IP addresses, re-checks every redirect, caps size and time, and returns
plain text only.
"""

from __future__ import annotations

import html
import ipaddress
import os
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

UA = "FixItDesk/1.0 (+https://github.com/mohammedhammoudeh8/is373-fixit-rag)"
MAX_BYTES = 1_500_000
MAX_TEXT = 6000


class BlockedURL(ValueError):
    """The URL isn't a public web address the agent may read."""


def _public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    addrs = {info[4][0] for info in infos}
    return bool(addrs) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs)


def check_url(url: str) -> str:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise BlockedURL("only public http(s) web pages can be read")
    if p.username or p.password:
        raise BlockedURL("URLs with credentials are not allowed")
    host = p.hostname
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal and not ipaddress.ip_address(host).is_global:
        raise BlockedURL("private or local addresses are not allowed")
    if host in ("localhost",) or host.endswith((".local", ".internal", ".localhost")):
        raise BlockedURL("private or local addresses are not allowed")
    if not _public_host(host):
        raise BlockedURL("that address doesn't resolve to a public web server")
    return url


def html_to_text(raw: str) -> tuple[str, str]:
    title = ""
    m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
    if m:
        title = html.unescape(re.sub(r"\s+", " ", m.group(1))).strip()
    raw = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header|form)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr)>", "\n", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return title, text


def fetch_page(url: str) -> dict:
    """Return {url, title, text} for a public page, or raise BlockedURL / httpx errors."""
    current = check_url(url)
    with httpx.Client(timeout=10, follow_redirects=False, headers={"User-Agent": UA}) as client:
        for _ in range(4):
            with client.stream("GET", current) as resp:
                if resp.is_redirect:
                    nxt = urljoin(current, resp.headers.get("location", ""))
                    current = check_url(nxt)
                    continue
                if resp.status_code != 200:
                    raise BlockedURL(f"the page returned HTTP {resp.status_code}")
                ctype = resp.headers.get("content-type", "")
                if "html" not in ctype and "text/plain" not in ctype:
                    raise BlockedURL("that link isn't a readable web page")
                body = b""
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        break
                raw = body.decode(resp.encoding or "utf-8", errors="replace")
                title, text = html_to_text(raw) if "html" in ctype else ("", raw)
                return {"url": current, "title": title or urlparse(current).hostname, "text": text[:MAX_TEXT]}
    raise BlockedURL("too many redirects")


def _tavily(query: str, key: str) -> list[dict]:
    r = httpx.post("https://api.tavily.com/search",
                   json={"api_key": key, "query": query, "max_results": 5, "search_depth": "basic"}, timeout=20)
    r.raise_for_status()
    return [{"title": x.get("title") or x["url"], "url": x["url"], "snippet": (x.get("content") or "")[:700]}
            for x in r.json().get("results", [])]


def _gemini_grounded(query: str, key: str, model: str) -> list[dict]:
    """Ask Gemini to search Google and summarise; return the pages it grounded on."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text":
            f"Search the web for: {query}\nSummarise the most useful, current findings for an IT help desk in "
            "under 200 words."}]}],
            "tools": [{"google_search": {}}], "generationConfig": {"temperature": 0.2}}
    r = httpx.post(url, params={"key": key}, json=body, timeout=30)
    r.raise_for_status()
    cand = (r.json().get("candidates") or [{}])[0]
    summary = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    chunks = cand.get("groundingMetadata", {}).get("groundingChunks", [])
    out = []
    for c in chunks[:6]:
        w = c.get("web") or {}
        if w.get("uri"):
            # Gemini returns a Google redirect link; its title is the real site (e.g. "support.microsoft.com")
            out.append({"title": w.get("title") or "web result", "url": w["uri"], "snippet": "",
                        "domain": (w.get("title") or "").removeprefix("www.")})
    if out:
        out[0]["snippet"] = summary[:900]
        for o in out[1:]:
            o["snippet"] = "(see the summary in the first result)"
    elif summary:
        out.append({"title": "Google search summary", "url": "https://www.google.com/search?q=" +
                    httpx.QueryParams({"q": query})["q"], "snippet": summary[:900]})
    return out


def web_search(query: str) -> list[dict]:
    """Return up to ~5 results: {title, url, snippet}. Raises on provider errors."""
    tav = os.environ.get("TAVILY_API_KEY")
    if tav:
        return _tavily(query, tav)
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise RuntimeError("no search provider configured")
    return _gemini_grounded(query, key, os.environ.get("SEARCH_MODEL", os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")))
