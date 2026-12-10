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


def test_chat_follow_up_uses_the_earlier_message(client):
    history = [{"role": "user", "content": "The printer says offline and nothing prints"},
               {"role": "assistant", "content": "Restart the printer [1]."}]
    d = client.post("/api/chat", json={"message": "That didn't work. What else can I try?", "history": history}).json()
    assert [p["chunk_id"] for p in d["passages"]][:2] == ["FD-PRINT-01#steps", "FD-PRINT-01#when-to-contact-it"]
    assert "Restart the printer" in client.calls[-1]["history"]      # model sees the conversation
    assert '<a class="cite"' in d["answer_html"]


def test_chat_new_topic_is_not_pulled_back_to_the_old_one(client):
    history = [{"role": "user", "content": "The printer says offline"}, {"role": "assistant", "content": "..."}]
    d = client.post("/api/chat", json={"message": "Now there's no sound from my headphones", "history": history}).json()
    assert d["passages"][0]["chunk_id"].startswith("FD-AUDIO-01")


def test_chat_off_topic_skips_the_model(client):
    d = client.post("/api/chat", json={"message": "When is the office holiday party?", "history": []}).json()
    assert d["passages"] == [] and d["confidence"]["label"] == "Not covered by any guide" and client.calls == []


def test_chat_rejects_empty_message(client):
    assert client.post("/api/chat", json={"message": "  ", "history": []}).status_code == 400


def test_ai_ticket_gets_the_whole_conversation(client, monkeypatch):
    seen = {}

    def fake_ticket(conversation, passages):
        seen["c"], seen["p"] = conversation, passages
        return {"text": "Summary: Printer offline after restart\nPriority: Normal - one user", "model": "stub", "error": None}
    monkeypatch.setattr(main, "write_ticket", fake_ticket)
    history = [{"role": "user", "content": "The printer says offline"},
               {"role": "assistant", "content": "Turn it off and on [1]."},
               {"role": "user", "content": "That didn't work"}]
    d = client.post("/api/ticket", json={"history": history, "chunks": ["FD-PRINT-01#steps", "bogus#id"]}).json()
    assert d["ticket"].startswith("Summary:")
    assert "User: That didn't work" in seen["c"] and "Fix-It Desk: Turn it off" in seen["c"]
    assert [p["chunk_id"] for p in seen["p"]] == ["FD-PRINT-01#steps"]      # unknown IDs dropped


def test_ai_ticket_needs_a_conversation(client):
    assert client.post("/api/ticket", json={"history": [], "chunks": []}).status_code == 400


@pytest.mark.parametrize("reply", ["i tried that it didnt work", "nope, still the same", "That didn't work. What else can I try?",
                                   "still not working", "ok what now"])
def test_typed_follow_ups_stay_on_the_same_guide(client, reply):
    history = [{"role": "user", "content": "Nobody can hear me on my Teams call"},
               {"role": "assistant", "content": "Check that you are not muted [1]."}]
    d = client.post("/api/chat", json={"message": reply, "history": history}).json()
    assert {p["chunk_id"].split("#")[0] for p in d["passages"]} == {"FD-TEAMS-01"}
    assert d["passages"][0]["chunk_id"] == "FD-TEAMS-01#steps"


def test_follow_up_that_names_a_new_problem_switches_guides(client):
    history = [{"role": "user", "content": "Nobody can hear me on my Teams call"}, {"role": "assistant", "content": "..."}]
    d = client.post("/api/chat", json={"message": "that didn't work, and now my second screen says no signal",
                                       "history": history}).json()
    assert d["passages"][0]["chunk_id"].startswith("FD-MONITOR-01")
