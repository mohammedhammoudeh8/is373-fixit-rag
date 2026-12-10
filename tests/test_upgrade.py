"""Checks for the v2 upgrade: BM25 + synonyms, abstention, citations, follow-ups, tickets, eval."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.rag import import_guides, retrieve
from eval.run import HELDOUT, evaluate

GUIDES = Path(__file__).resolve().parent.parent / "guides"


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "t.sqlite3"
    import_guides(GUIDES, path)
    return path


@pytest.fixture()
def client(db, monkeypatch):
    calls = []

    def fake_generate(q, passages, history=None):
        calls.append({"q": q, "history": history, "n": len(passages)})
        return {"answer": "Restart the printer [1]. Clear the queue [2]. Ignore [9].", "model": "stub", "error": None}
    monkeypatch.setattr(main, "DB", db)
    monkeypatch.setattr(main, "generate", fake_generate)
    c = TestClient(main.app)
    c.calls = calls
    return c


def top(db, q):
    hits = retrieve(db, q)
    return hits[0]["source_id"] if hits else None


@pytest.mark.parametrize("q,expected", [
    ("I can't get online at my desk", "FD-WIFI-01"),          # online -> wifi internet
    ("My mic isn't working on video calls", "FD-TEAMS-01"),   # mic -> microphone
    ("Got a sketchy message pretending to be my boss asking for money", "FD-PHISH-01"),
    ("Remote access to work won't connect from my house", "FD-VPN-01"),
])
def test_synonyms_reach_the_right_guide(db, q, expected):
    assert top(db, q) == expected


@pytest.mark.parametrize("q", ["How much vacation time do I have left?", "When is the office holiday party?",
                               "Can you approve my expense report?", "Order more coffee for the break room"])
def test_generic_or_lone_words_do_not_count_as_a_match(db, q):
    assert retrieve(db, q) == []


def test_eval_scores_do_not_regress(db):
    tune, held = evaluate(db), evaluate(db, HELDOUT)
    assert tune["hit_at_1"] >= 0.95 and tune["abstain_rate"] >= 0.85
    assert held["hit_at_1"] >= 0.8 and held["abstain_rate"] >= 0.66


def test_answer_numbers_link_to_the_cited_passages(client):
    html = client.post("/ask", data={"question": "The printer says offline"}).text
    assert 'class="cite" href="/chunks/FD-PRINT-01%23' in html
    assert "[9]" in html and 'title="' in html            # out-of-range citation stays plain text
    assert "Strong match" in html


def test_not_covered_skips_the_model_and_says_so(client):
    html = client.post("/ask", data={"question": "What is the best pizza place in Newark?"}).text
    assert "Not covered by any guide" in html and client.calls == []


def test_follow_up_keeps_the_earlier_question(client):
    html = client.post("/ask", data={"question": "that didn't work", "prev": "The printer says offline"}).text
    assert client.calls[-1]["history"] == "User asked: The printer says offline"
    assert "FD-PRINT-01" in html and "Following up on" in html


def test_ticket_lists_what_was_tried_and_flags_security(client):
    r = client.get("/ticket", params={"q": "I clicked a scam link and typed my password",
                                      "chunks": "FD-PHISH-01#steps,FD-PHISH-01#when-to-contact-it"})
    assert r.status_code == 200
    assert "Priority: High" in r.text and "Suspicious email or clicked a bad link" in r.text
    assert "FD-PHISH-01#steps" in r.text


def test_eval_page_runs(client):
    r = client.get("/eval")
    assert r.status_code == 200 and "held-out" in r.text.lower()
