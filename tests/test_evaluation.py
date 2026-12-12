"""Checks on the evaluation data and scoring rules. Ollama is not needed."""
import json

import pytest

import rag_core
from evaluation import run

with open(run.QUESTIONS_FILE, encoding="utf-8") as f:
    CASES = json.load(f)


def test_every_evidence_phrase_is_inside_a_chunk_of_its_source():
    items = rag_core.load_chunks(run.CORPUS_DIR)
    hits = [(item, 1.0) for item in items]

    missing = [c["question"] for c in CASES
               if c.get("answerable", True) and run.evidence_rank(c, hits) is None]

    assert missing == []


@pytest.mark.parametrize("answer, correct", [
    ("It runs for 5 minutes.", True),
    ("Five.", True),
    ("It runs for 45 minutes.", False),
    ("It holds 0.5 litres.", False),
    ("See [lamp.md #5].", False),
    ("I don't know, maybe 5.", False),
])
def test_scoring_answerable_questions(answer, correct):
    assert run.is_correct({"expected": [["five", "5"]]}, answer) is correct


def test_citations_that_match_no_retrieved_chunk_are_reported():
    hits = [({"source": "a.md", "page": None, "chunk": 1}, 0.9)]

    assert run.invented_citations(hits, "Yes [a.md #1], also [a.md #4].") == ["a.md #4"]


@pytest.mark.parametrize("answer, correct", [
    ("I don't know.", True),
    ("I don’t know.", True),
    ("The price is not mentioned in the context.", True),
    ("It costs 30 pounds.", False),
])
def test_scoring_unanswerable_questions(answer, correct):
    assert run.is_correct({"answerable": False}, answer) is correct
