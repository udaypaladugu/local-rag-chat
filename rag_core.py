"""Core of the local document Q&A pipeline: load, chunk, embed, retrieve, answer.

This module never prints or exits, so it can be used by the CLI, tests or a web
service. Warnings and progress go to the "rag_core" logger.
"""
import glob
import json
import logging
import os

import numpy as np
import ollama
from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
INDEX_FILE = os.path.join(BASE_DIR, "index.json")
SUPPORTED = (".txt", ".md", ".pdf")
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
CHUNK_WORDS = 250   # size of each chunk, in words
OVERLAP = 50        # words shared between neighbouring chunks
TOP_K = 4           # how many chunks to give the model per question
BATCH = 16          # chunks embedded per call

SYSTEM_PROMPT = (
    "Answer the question using only the context provided. "
    "Cite the source in brackets, exactly as labelled in the context, e.g. [file.pdf p.2 #3]. "
    "If the answer is not in the context, say you don't know."
)

logger = logging.getLogger(__name__)


class NoContentError(Exception):
    """Raised when the documents folder holds nothing that can be indexed."""


def chunk_text(text):
    words = text.split()
    step = CHUNK_WORDS - OVERLAP
    chunks = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + CHUNK_WORDS])
        if piece:
            chunks.append(piece)
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def read_segments(path):
    """Return a list of (page_number, text). page_number is None for non-PDF files."""
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return [(n, page.extract_text() or "") for n, page in enumerate(reader.pages, start=1)]
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(None, f.read())]


def label(item):
    page = f" p.{item['page']}" if item.get("page") else ""
    return f"{item['source']}{page} #{item['chunk']}"


def load_chunks(docs_dir=DOCS_DIR):
    """Chunk every supported file under docs_dir. Unreadable or empty files are skipped."""
    items = []
    pattern = os.path.join(docs_dir, "**", "*")
    for path in sorted(glob.glob(pattern, recursive=True)):
        if not path.lower().endswith(SUPPORTED):
            continue
        source = os.path.relpath(path, docs_dir)
        try:
            segments = read_segments(path)
        except Exception as e:
            logger.warning("could not read %s: %s", source, e)
            continue
        number = 0
        for page, text in segments:
            for piece in chunk_text(text):
                number += 1
                items.append({"source": source, "page": page, "chunk": number, "text": piece})
        if number == 0:
            logger.warning("%s has no extractable text (empty, or a scanned PDF) - skipped.", source)
    return items


def embed(texts):
    result = ollama.embed(model=EMBED_MODEL, input=texts)
    return np.array(result["embeddings"], dtype=float)


def embed_items(items, embed_fn=embed):
    """Embed the text of each item, in batches, and return a list of vectors."""
    logger.info("Embedding %d chunks (first run only)...", len(items))
    vectors = []
    for i in range(0, len(items), BATCH):
        batch = [item["text"] for item in items[i:i + BATCH]]
        vectors.extend(embed_fn(batch).tolist())
    return vectors


def build_index(docs_dir=DOCS_DIR, index_file=INDEX_FILE, embed_fn=embed):
    """Embed all documents, save the index and return (items, vectors)."""
    items = load_chunks(docs_dir)
    if not items:
        raise NoContentError(
            f'No readable .txt, .md or .pdf content found in "{docs_dir}". Add some and run again.'
        )
    vectors = embed_items(items, embed_fn)
    # Write to a temporary file first, so a failed write never leaves a broken index.
    temp_file = index_file + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump({"items": items, "vectors": vectors}, f)
    os.replace(temp_file, index_file)
    return items, np.array(vectors, dtype=float)


def load_index(docs_dir=DOCS_DIR, index_file=INDEX_FILE, rebuild=False, embed_fn=embed):
    """Return (items, vectors) from the saved index, building it if needed."""
    if rebuild or not os.path.exists(index_file):
        return build_index(docs_dir, index_file, embed_fn)
    with open(index_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["items"], np.array(data["vectors"], dtype=float)


def retrieve(question, items, vectors, top_k=TOP_K, embed_fn=embed):
    """Return the top_k (item, cosine_score) pairs, best first."""
    q = embed_fn([question])[0]
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q) + 1e-9
    scores = vectors @ q / norms
    best = np.argsort(scores)[::-1][:top_k]
    return [(items[i], float(scores[i])) for i in best]


def build_messages(question, hits):
    context = "\n\n".join(
        f"[{label(item)}]\n{item['text']}" for item, _ in hits
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def answer(question, hits, options=None):
    """Ask the chat model. options are Ollama model options, such as temperature."""
    response = ollama.chat(model=CHAT_MODEL, messages=build_messages(question, hits), options=options)
    return response["message"]["content"]
