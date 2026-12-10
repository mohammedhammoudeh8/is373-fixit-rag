"""Peer review fixes: chunk links open the right passage (#2), steps keep their line breaks (#1)."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.rag import import_guides

GUIDES = Path(__file__).resolve().parent.parent / "guides"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db = tmp_path / "t.sqlite3"
    import_guides(GUIDES, db)
    monkeypatch.setattr(main, "DB", db)
    monkeypatch.setattr(main, "generate", lambda q, p, history=None: {"answer": "stub [1]", "model": "stub", "error": None})
    return TestClient(main.app)


def follow_chunk_links(client, html):
    hrefs = re.findall(r"href=['\"](/chunks/[^'\"]+)['\"]", html)
    assert hrefs, "page has no chunk links"
    for href in hrefs:
        assert "#" not in href, href
        r = client.get(href)
        assert r.status_code == 200, href
        assert "Stored chunk" in r.text


def test_answer_page_chunk_links_open_the_stored_passage(client):
    r = client.post("/ask", data={"question": "The printer says offline"})
    follow_chunk_links(client, r.text)


def test_source_page_chunk_links_open_the_stored_passage(client):
    follow_chunk_links(client, client.get("/sources/FD-PRINT-01").text)


def test_retrieved_steps_keep_their_line_breaks(client):
    r = client.post("/ask", data={"question": "The printer says offline"})
    assert 'class="steps"' in r.text
    assert ".steps{white-space:pre-line}" in r.text
