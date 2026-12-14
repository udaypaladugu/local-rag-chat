"""Store tests. Ollama is replaced with a fake.

The PostgreSQL tests run only when RAG_TEST_DATABASE_URL points at a database
with pgvector. They use their own table, rag_test_chunks, and drop it.
"""
import os

import ollama
import pytest
from fastapi.testclient import TestClient

import api
import rag_core
import rag_store

DATABASE_URL = os.environ.get("RAG_TEST_DATABASE_URL")
TEST_TABLE = "rag_test_chunks"
needs_database = pytest.mark.skipif(not DATABASE_URL, reason="RAG_TEST_DATABASE_URL is not set")


def fake_embed(model, input):
    """Count the words "cat" and "dog". The third number keeps vectors non-zero."""
    return {"embeddings": [[t.split().count("cat"), t.split().count("dog"), 0.1] for t in input]}


@pytest.fixture(autouse=True)
def fake_ollama(monkeypatch):
    monkeypatch.setattr(ollama, "embed", fake_embed)


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.txt").write_text("cat cat cat", encoding="utf-8")
    (folder / "b.txt").write_text("dog dog", encoding="utf-8")
    (folder / "c.txt").write_text("cat dog", encoding="utf-8")
    return folder


def drop_test_table():
    import psycopg

    with psycopg.connect(DATABASE_URL) as connection:
        connection.execute(f"DROP TABLE IF EXISTS {TEST_TABLE}")


@pytest.fixture
def pg_store(docs):
    drop_test_table()
    yield rag_store.PgStore(DATABASE_URL, str(docs), table=TEST_TABLE)
    drop_test_table()


@pytest.fixture(params=["json", pytest.param("postgres", marks=needs_database)])
def store(request, tmp_path, docs):
    if request.param == "json":
        return rag_store.JsonStore(str(docs), str(tmp_path / "index.json"))
    return request.getfixturevalue("pg_store")


def sources(hits):
    return [item["source"] for item, _ in hits]


def test_open_store_uses_json_unless_a_database_url_is_given():
    assert isinstance(rag_store.open_store(), rag_store.JsonStore)
    assert isinstance(rag_store.open_store(database_url="postgresql://x"), rag_store.PgStore)


def test_search_before_indexing_reports_a_missing_index(store):
    assert not store.exists()
    with pytest.raises(rag_store.IndexMissingError):
        store.search("cat")


def test_rebuild_then_search(store):
    assert len(store.rebuild()) == 3
    assert store.exists()
    assert store.count() == 3

    hits = store.search("dog", top_k=2)

    assert sources(hits) == ["b.txt", "c.txt"]
    assert hits[0][0] == {"source": "b.txt", "page": None, "chunk": 1, "text": "dog dog"}
    assert hits[0][1] > hits[1][1]


def test_rebuild_replaces_the_previous_index(store, docs):
    store.rebuild()
    (docs / "a.txt").unlink()

    store.rebuild()

    assert store.count() == 2
    assert "a.txt" not in sources(store.search("cat"))


def test_rebuild_with_no_documents_keeps_the_previous_index(store, docs):
    store.rebuild()
    for path in docs.iterdir():
        path.unlink()

    with pytest.raises(rag_core.NoContentError):
        store.rebuild()
    assert store.count() == 3


@needs_database
def test_postgres_ranks_and_scores_like_json(tmp_path, docs, pg_store):
    json_store = rag_store.JsonStore(str(docs), str(tmp_path / "index.json"))
    json_store.rebuild()
    pg_store.rebuild()

    for question in ("cat", "dog", "cat dog dog"):
        expected, actual = json_store.search(question), pg_store.search(question)
        assert sources(actual) == sources(expected)
        assert [s for _, s in actual] == pytest.approx([s for _, s in expected], abs=1e-6)


@needs_database
def test_postgres_reports_vectors_of_the_wrong_size(pg_store, monkeypatch):
    pg_store.rebuild()
    monkeypatch.setattr(ollama, "embed", lambda model, input: {"embeddings": [[1.0, 0.0]]})

    with pytest.raises(rag_store.IndexDamagedError):
        pg_store.search("cat")


def test_unreachable_database_gives_503_without_connection_details():
    app = api.create_app(api_key="k", database_url="postgresql://rag:secretpw@127.0.0.1:1/rag")

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "cat"}, headers={"X-API-Key": "k"})

    assert response.status_code == 503
    assert "database" in response.json()["detail"]
    assert "127.0.0.1" not in response.text and "secretpw" not in response.text
