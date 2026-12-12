# Local Document Q&A Chatbot (RAG)

A small retrieval-augmented generation (RAG) chatbot that answers questions from a folder of documents. It runs entirely on your own computer, using free, local models through [Ollama](https://ollama.com). No cloud account or API key is needed, and no documents leave your machine.

## How it works

```mermaid
flowchart LR
    A[Documents in /docs] --> B[Split into chunks]
    B --> C[Embed each chunk]
    C --> D[(index.json)]
    Q[User question] --> E[Embed question]
    E --> F[Cosine similarity search]
    D --> F
    F --> G[Top 4 chunks]
    G --> H[LLM answers using only those chunks]
    H --> I[Answer with sources]
```

1. **Ingest:** Every `.txt`, `.md` and `.pdf` file in `docs/` is split into chunks of about 250 words, with 50 words of overlap between neighbouring chunks.
2. **Embed:** Each chunk is converted into a vector with the `nomic-embed-text` model and saved to `index.json`, so this step runs only once.
3. **Retrieve:** The question is embedded the same way, and the four chunks with the highest cosine similarity are selected.
4. **Generate:** The chunks and the question go to `llama3.2` with instructions to answer only from the supplied text, cite the source (for example `[notes.md #2]`), and say "I don't know" when the answer isn't there.

## Requirements

- Python 3.9 or newer
- [Ollama](https://ollama.com) installed and running
- About 8 GB of RAM (the chat model is small, but it is slower without a GPU)

## Setup

```bash
# 1. Download the models (once)
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Create a virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate        # Windows (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# 3. Add your documents
mkdir docs                    # then copy .txt, .md or .pdf files into it
```

## Usage

```bash
python rag_chat.py             # starts the chat; builds the index on the first run
python rag_chat.py --reindex   # rebuilds the index after you add or change documents
```

Example session:

```
You: How do I do X?

Bot: <answer based on your documents> [guide.md #3]

Sources: guide.md #3, guide.md #4, notes.txt #1, guide.md #1
```

Type `exit` to quit.

## Configuration

These constants are at the top of `rag_chat.py`:

| Setting | Default | Meaning |
|---|---|---|
| `DOCS_DIR` | `docs` | Folder that holds the documents |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama model used for embeddings |
| `CHAT_MODEL` | `llama3.2` | Ollama model used to write answers |
| `CHUNK_WORDS` | `250` | Chunk size, in words |
| `OVERLAP` | `50` | Words shared between neighbouring chunks |
| `TOP_K` | `4` | Chunks sent to the model per question |

## Design choices

- **Plain Python and numpy:** The index is a JSON file and similarity search is a matrix operation. This keeps the pipeline easy to read, with no database or framework to install.
- **Overlapping chunks:** The overlap reduces the chance that an answer is split across two chunks.
- **Grounded answers:** The prompt restricts the model to the retrieved text and asks for citations, which makes answers easier to check and cuts down on made-up details.
- **Local models:** Everything runs offline, so private documents stay on your machine.

## Limitations

- Reads `.txt`, `.md` and `.pdf` files only. PDFs must contain selectable text, because there is no OCR for scanned pages.
- Chunks by word count and ignores document structure such as headings.
- Rebuilds the whole index on `--reindex`, with no incremental updates.
- A small local model can miss details or misread sources, so check important answers against the cited text.
- No access control, conversation memory or automated evaluation yet.

## Roadmap

- [ ] Evaluation set of test questions with expected answers, to measure retrieval and answer quality
- [ ] REST API (FastAPI) with authentication and error handling
- [ ] Hybrid search (keyword plus vector) and reranking
- [ ] Incremental indexing of changed files
- [ ] Per-document access control
- [ ] Cloud variant using Azure OpenAI and Azure AI Search
