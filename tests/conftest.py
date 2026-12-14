import pytest


@pytest.fixture(autouse=True)
def no_real_database(monkeypatch):
    """Tests rebuild indexes, so never let them touch the database you use yourself."""
    monkeypatch.delenv("RAG_DATABASE_URL", raising=False)
