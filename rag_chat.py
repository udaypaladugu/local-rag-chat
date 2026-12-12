"""Local document Q&A chatbot (RAG) using Ollama. Runs fully offline and free.

Setup (once):
  1. Install Ollama from https://ollama.com
  2. ollama pull llama3.2
     ollama pull nomic-embed-text
  3. pip install ollama numpy pypdf
  4. Put .txt, .md and .pdf files in a folder named "docs" next to this script.

Run:
  python rag_chat.py             # chat; builds the index on the first run
  python rag_chat.py --reindex   # rebuild the index after adding or changing docs
"""
import glob
import json
import os
import sys

import numpy as np
import ollama
from pypdf import PdfReader

DOCS_DIR = "docs"
INDEX_FILE = "index.json"
SUPPORTED = (".txt", ".md", ".pdf")
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
CHUNK_WORDS = 250   # size of each chunk, in words
OVERLAP = 50        # words shared between neighbouring chunks
TOP_K = 4           # how many chunks to give the model per question
BATCH = 16          # chunks embedded per call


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


def load_chunks():
    items = []
    pattern = os.path.join(DOCS_DIR, "**", "*")
    for path in sorted(glob.glob(pattern, recursive=True)):
        if not path.lower().endswith(SUPPORTED):
            continue
        source = os.path.relpath(path, DOCS_DIR)
        try:
            segments = read_segments(path)
        except Exception as e:
            print(f"Warning: could not read {source}: {e}")
            continue
        number = 0
        for page, text in segments:
            for piece in chunk_text(text):
                number += 1
                items.append({"source": source, "page": page, "chunk": number, "text": piece})
        if number == 0:
            print(f"Warning: {source} has no extractable text (empty, or a scanned PDF) - skipped.")
    return items


def embed(texts):
    result = ollama.embed(model=EMBED_MODEL, input=texts)
    return np.array(result["embeddings"], dtype=float)


def build_index():
    items = load_chunks()
    if not items:
        sys.exit(f'No readable .txt, .md or .pdf content found in "{DOCS_DIR}". Add some and run again.')
    print(f"Embedding {len(items)} chunks (first run only)...")
    vectors = []
    for i in range(0, len(items), BATCH):
        batch = [item["text"] for item in items[i:i + BATCH]]
        vectors.extend(embed(batch).tolist())
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump({"items": items, "vectors": vectors}, f)
    return items, np.array(vectors, dtype=float)


def load_index():
    if "--reindex" in sys.argv or not os.path.exists(INDEX_FILE):
        return build_index()
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["items"], np.array(data["vectors"], dtype=float)


def retrieve(question, items, vectors):
    q = embed([question])[0]
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q) + 1e-9
    scores = vectors @ q / norms
    best = np.argsort(scores)[::-1][:TOP_K]
    return [(items[i], float(scores[i])) for i in best]


def answer(question, hits):
    context = "\n\n".join(
        f"[{label(item)}]\n{item['text']}" for item, _ in hits
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the question using only the context provided. "
                "Cite the source in brackets, exactly as labelled in the context, e.g. [file.pdf p.2 #3]. "
                "If the answer is not in the context, say you don't know."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    response = ollama.chat(model=CHAT_MODEL, messages=messages)
    return response["message"]["content"]


def main():
    items, vectors = load_index()
    print(f"Loaded {len(items)} chunks. Ask a question (type 'exit' to quit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        hits = retrieve(question, items, vectors)
        print("\nBot:", answer(question, hits))
        print("\nSources:", ", ".join(label(h) for h, _ in hits), "\n")


if __name__ == "__main__":
    main()
