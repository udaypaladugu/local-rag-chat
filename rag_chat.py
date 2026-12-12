"""Local document Q&A chatbot (RAG) using Ollama. Runs fully offline and free.

Setup (once):
  1. Install Ollama from https://ollama.com
  2. ollama pull llama3.2
     ollama pull nomic-embed-text
  3. pip install -r requirements.txt
  4. Put .txt, .md and .pdf files in the "docs" folder.

Run (from the project folder):
  python rag_chat.py             # chat; builds the index on the first run
  python rag_chat.py --reindex   # rebuild the index after adding or changing docs
"""
import logging
import sys

import rag_core


class ConsoleFormatter(logging.Formatter):
    def format(self, record):
        prefix = "Warning: " if record.levelno >= logging.WARNING else ""
        return prefix + super().format(record)


def main():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ConsoleFormatter())
    rag_core.logger.addHandler(handler)
    rag_core.logger.setLevel(logging.INFO)
    try:
        items, vectors = rag_core.load_index(rebuild="--reindex" in sys.argv)
    except rag_core.NoContentError as e:
        sys.exit(str(e))
    print(f"Loaded {len(items)} chunks. Ask a question (type 'exit' to quit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        hits = rag_core.retrieve(question, items, vectors)
        print("\nBot:", rag_core.answer(question, hits))
        print("\nSources:", ", ".join(rag_core.label(h) for h, _ in hits), "\n")


if __name__ == "__main__":
    main()
