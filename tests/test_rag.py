"""Checks for import, retrieval and abstention (no network; generation not called)."""

from pathlib import Path

import pytest

from app.rag import connect, import_guides, retrieve

GUIDES = Path(__file__).resolve().parent.parent / "guides"


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "t.sqlite3"
    import_guides(GUIDES, path)
    return path


def top_source(db, q):
    hits = retrieve(db, q)
    return hits[0]["source_id"] if hits else None


def test_import_creates_fifteen_sources_and_heading_chunks(db):
    with connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 15
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 60


def test_reimport_does_not_duplicate(db):
    import_guides(GUIDES, db)
    with connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 60


@pytest.mark.parametrize("question,expected", [
    ("How do I reset my password?", "FD-PASS-01"),
    ("My laptop won't see the office internet.", "FD-WIFI-01"),
    ("The printer says offline and nothing prints.", "FD-PRINT-01"),
])
def test_evaluation_questions_find_expected_guide(db, question, expected):
    assert top_source(db, question) == expected


@pytest.mark.xfail(strict=True, reason=(
    "Still a known limit after the BM25 upgrade: 'call IT' maps to 'contact', but one "
    "shared word is too weak to pass the lone-word rule, so it abstains. Embeddings could fix this."))
def test_call_it_question_returns_when_to_contact_it_sections(db):
    hits = retrieve(db, "When should I stop and call IT instead of fixing it myself?")
    assert hits and all(h["heading"] == "When to contact IT" for h in hits)
    assert len({h["source_id"] for h in hits}) > 1


def test_unrelated_question_gets_no_passages(db):
    assert retrieve(db, "What is the best pizza place in Newark?") == []
