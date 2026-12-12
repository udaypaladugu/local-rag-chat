"""REST API for the document Q&A pipeline.

Set an API key, then start the server from the project folder:
  $env:RAG_API_KEY = "choose-a-long-random-string"     # PowerShell
  uvicorn api:app

Interactive documentation is then at http://127.0.0.1:8000/docs
"""
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from typing import List, Optional

import ollama
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

import rag_core

logger = logging.getLogger(__name__)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(rag_core.TOP_K, ge=1, le=20, description="Chunks to give the model.")


class Source(BaseModel):
    label: str
    source: str
    page: Optional[int]
    chunk: int
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]


class ReindexResponse(BaseModel):
    documents: int
    chunks: int


class Error(BaseModel):
    detail: str


def require_api_key(request: Request, key: Optional[str] = Depends(api_key_header)):
    expected = request.app.state.api_key
    if key is None or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


def error_responses(*codes):
    return {code: {"model": Error} for code in codes}


def create_app(api_key=None, docs_dir=None, index_file=None):
    """Build the app. Arguments default to RAG_API_KEY, RAG_DOCS_DIR and RAG_INDEX_FILE."""

    @asynccontextmanager
    async def lifespan(app):
        app.state.api_key = api_key or os.environ.get("RAG_API_KEY")
        if not app.state.api_key:
            raise RuntimeError("Set the RAG_API_KEY environment variable before starting the API.")
        app.state.docs_dir = docs_dir or os.environ.get("RAG_DOCS_DIR", rag_core.DOCS_DIR)
        app.state.index_file = index_file or os.environ.get("RAG_INDEX_FILE", rag_core.INDEX_FILE)
        app.state.index = None          # (items, vectors), loaded on first use
        app.state.reindex_lock = threading.Lock()
        yield

    app = FastAPI(
        title="Local Document Q&A",
        description="Answers questions from local documents using models run by Ollama.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.exception_handler(ConnectionError)
    def ollama_unreachable(request, exc):
        logger.error("Cannot reach Ollama: %s", exc)
        return JSONResponse({"detail": "Cannot reach Ollama. Is it running?"}, status_code=503)

    @app.exception_handler(ollama.ResponseError)
    def ollama_failed(request, exc):
        logger.error("Ollama returned an error: %s", exc)
        return JSONResponse(
            {"detail": "Ollama could not complete the request. Check that the models are pulled."},
            status_code=502,
        )

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses=error_responses(401, 409, 502, 503),
        dependencies=[Depends(require_api_key)],
        summary="Answer a question from the indexed documents",
    )
    def ask(body: AskRequest):
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="The question is blank.")
        if app.state.index is None:
            if not os.path.exists(app.state.index_file):
                raise HTTPException(status_code=409, detail="No index yet. Call POST /reindex first.")
            try:
                app.state.index = rag_core.load_index(app.state.docs_dir, app.state.index_file)
            except (ValueError, KeyError):
                logger.exception("Could not read the index file")
                raise HTTPException(status_code=409, detail="The index is damaged. Call POST /reindex.")
        items, vectors = app.state.index
        hits = rag_core.retrieve(question, items, vectors, top_k=body.top_k)
        return AskResponse(
            answer=rag_core.answer(question, hits),
            sources=[
                Source(
                    label=rag_core.label(item),
                    source=item["source"],
                    page=item["page"],
                    chunk=item["chunk"],
                    score=score,
                )
                for item, score in hits
            ],
        )

    @app.post(
        "/reindex",
        response_model=ReindexResponse,
        responses=error_responses(401, 409, 422, 502, 503),
        dependencies=[Depends(require_api_key)],
        summary="Rebuild the index from the documents folder",
    )
    def reindex():
        if not app.state.reindex_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="A re-index is already running.")
        try:
            items, vectors = rag_core.build_index(app.state.docs_dir, app.state.index_file)
            app.state.index = (items, vectors)
        except rag_core.NoContentError:
            # The exception text holds a server path, so send a fixed message instead.
            raise HTTPException(status_code=422, detail="There are no readable documents to index.")
        finally:
            app.state.reindex_lock.release()
        return ReindexResponse(documents=len({i["source"] for i in items}), chunks=len(items))

    return app


app = create_app()
