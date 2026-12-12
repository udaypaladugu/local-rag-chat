"""API tests. Ollama is replaced with fakes, so nothing needs to be running."""
import json

import ollama
import pytest
from fastapi.testclient import TestClient

import api
import export_openapi

KEY = "test-key"
AUTH = {"X-API-Key": KEY}


@pytest.fixture(autouse=True)
def fake_ollama(monkeypatch):
    monkeypatch.setattr(ollama, "embed", lambda model, input: {"embeddings": [[1.0, 0.0]] * len(input)})
    monkeypatch.setattr(ollama, "chat", lambda **kwargs: {"message": {"content": "Blue."}})


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "sky.txt").write_text("The sky is blue.", encoding="utf-8")
    return folder


@pytest.fixture
def client(tmp_path, docs):
    app = api.create_app(api_key=KEY, docs_dir=str(docs), index_file=str(tmp_path / "index.json"))
    with TestClient(app) as test_client:
        yield test_client


def ask(client, **body):
    return client.post("/ask", json={"question": "What colour is the sky?", **body}, headers=AUTH)


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": b"\xff"}])
@pytest.mark.parametrize("path", ["/ask", "/reindex"])
def test_requests_without_the_right_key_are_rejected(client, path, headers):
    response = client.post(path, json={"question": "hi"}, headers=headers)

    assert response.status_code == 401


def test_server_refuses_to_start_without_a_key(monkeypatch):
    monkeypatch.delenv("RAG_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="RAG_API_KEY"):
        with TestClient(api.create_app()):
            pass


def test_ask_before_indexing_says_to_reindex(client):
    response = ask(client)

    assert response.status_code == 409
    assert "/reindex" in response.json()["detail"]


def test_reindex_then_ask(client):
    assert client.post("/reindex", headers=AUTH).json() == {"documents": 1, "chunks": 1}

    body = ask(client).json()

    assert body["answer"] == "Blue."
    assert body["sources"][0]["label"] == "sky.txt #1"
    assert body["sources"][0]["page"] is None


def test_reindex_picks_up_new_documents(client, docs):
    client.post("/reindex", headers=AUTH)
    (docs / "sea.txt").write_text("The sea is green.", encoding="utf-8")

    client.post("/reindex", headers=AUTH)

    assert len(ask(client).json()["sources"]) == 2


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {"question": "x" * 2001},
                                  {"top_k": 0}, {"top_k": 21}])
def test_invalid_requests_are_rejected(client, body):
    assert ask(client, **body).status_code == 422


def test_reindex_with_no_documents_does_not_leak_paths(client, docs):
    (docs / "sky.txt").unlink()

    response = client.post("/reindex", headers=AUTH)

    assert response.status_code == 422
    assert str(docs) not in response.text


def test_damaged_index_is_reported(client, tmp_path):
    (tmp_path / "index.json").write_text("{not json", encoding="utf-8")

    assert ask(client).status_code == 409


def test_second_reindex_is_refused_while_one_runs(client):
    client.app.state.reindex_lock.acquire()

    assert client.post("/reindex", headers=AUTH).status_code == 409


@pytest.mark.parametrize("error, status", [
    (ConnectionError("refused"), 503),
    (ollama.ResponseError("model not found", 404), 502),
])
def test_ollama_failures_become_clear_errors(client, monkeypatch, error, status):
    client.post("/reindex", headers=AUTH)

    def fail(**kwargs):
        raise error

    monkeypatch.setattr(ollama, "chat", fail)

    response = ask(client)

    assert response.status_code == status
    assert "Ollama" in response.json()["detail"]


def test_openapi_describes_both_endpoints_and_the_key(client):
    schema = client.get("/openapi.json").json()

    assert set(schema["paths"]) == {"/ask", "/reindex"}
    assert "APIKeyHeader" in schema["components"]["securitySchemes"]


def test_saved_openapi_file_is_up_to_date():
    with open(export_openapi.SPEC_FILE, encoding="utf-8") as f:
        saved = json.load(f)

    assert saved == api.app.openapi(), "Run: python export_openapi.py"
