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
4. **Generate:** The chunks and the question go to `llama3.2` with instructions to answer only from the supplied text, cite the source (for example `[report.pdf p.1 #2]`, or `[notes.md #2]` for files without pages), and say "I don't know" when the answer isn't there.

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

# 3. Add your documents: copy .txt, .md or .pdf files into the docs folder
```

## Usage

```bash
python rag_chat.py             # starts the chat; builds the index on the first run
python rag_chat.py --reindex   # rebuilds the index after you add or change documents
```

Example session:

```
You: How do I do X?

Bot: <answer based on your documents> [guide.pdf p.2 #3]

Sources: guide.pdf p.2 #3, guide.pdf p.3 #4, notes.txt #1, guide.pdf p.1 #1
```

Type `exit` to quit.

## REST API

Set an API key and start the server. The server will not start without a key.

```powershell
$env:RAG_API_KEY = "choose-a-long-random-string"    # macOS/Linux: export RAG_API_KEY=...
uvicorn api:app
```

Interactive OpenAPI documentation is at http://127.0.0.1:8000/docs (use **Authorize** to enter the key).

The specification is also saved in [`openapi.json`](openapi.json), which you can import into tools such as Postman or Swagger Editor without starting the server. After changing the API, run `python export_openapi.py`; a test fails if the file is out of date.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /reindex` | none | Number of documents and chunks indexed |
| `POST /ask` | `{"question": "...", "top_k": 4}` (`top_k` is optional, 1 to 20) | The answer, plus each retrieved chunk with its file, page and similarity score |

Both need the key in an `X-API-Key` header. From a second PowerShell window:

```powershell
$headers = @{ "X-API-Key" = "choose-a-long-random-string" }
Invoke-RestMethod -Method Post http://127.0.0.1:8000/reindex -Headers $headers
Invoke-RestMethod -Method Post http://127.0.0.1:8000/ask -Headers $headers `
  -ContentType "application/json" -Body '{"question": "What is the returns period?"}'
```

| Status | Meaning |
|---|---|
| 401 | Missing or wrong API key |
| 409 | No index yet, the index file is damaged, or a re-index is already running |
| 422 | Invalid request, or no readable documents to index |
| 502 | Ollama returned an error, for example a model that has not been pulled |
| 503 | Ollama is not running, or the database cannot be reached |

`RAG_DOCS_DIR` and `RAG_INDEX_FILE` change where the API reads documents and stores the index. The server keeps the index in memory, so after re-indexing from the command line, call `POST /reindex` or restart it.

The API has a single shared key and no HTTPS or rate limiting. It listens on your own computer only by default; add those protections before exposing it to a network.

## Evaluation

[`evaluation/`](evaluation/) holds eight invented documents about a fictional appliance company and 21 questions: 17 that the documents answer and 4 that they don't.

```bash
python -m evaluation.run    # needs Ollama; writes evaluation/results.json
```

Results with `llama3.2`, `nomic-embed-text`, 16 chunks and temperature 0:

| Measure | Result |
|---|---|
| Evidence in the top 4 chunks | 16/17 |
| Evidence ranked first | 15/17 |
| Correct answers | 15/17 |
| Unanswerable questions refused | 4/4 |
| Answers citing the right document | 6/17 |
| Answers with an invented citation | 1/21 |

What the results show:

- **Citations are the weakest part.** The model usually leaves them out, and once cited a chunk that does not exist. Rely on the source list the program returns, which comes from retrieval, not on citations inside the answer.
- **One retrieval miss.** For the question about registering a product, the right chunk was not in the top 4, so the model said it didn't know.
- **One over-cautious refusal.** Asked whether the company delivers to France, the model had the right chunk ranked first but did not infer "no" from "United Kingdom and Ireland only".
- **A similarity threshold would not work here.** The best chunk scored 0.59 to 0.78 for answerable questions and 0.63 to 0.75 for unanswerable ones, so the score alone cannot tell them apart.

The corpus is small and the questions are straightforward, so treat these numbers as a baseline for comparing changes, not as a measure of accuracy on your own documents. Answers are scored by looking for expected words and refusal phrases, which can misjudge unusual wording.

## PostgreSQL with pgvector (optional)

By default the index is kept in `index.json`. To keep it in PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension instead, install the extra dependency and set `RAG_DATABASE_URL`. The command line and the API both use it.

```powershell
pip install -r requirements-postgres.txt
docker compose up -d                                  # local PostgreSQL with pgvector; needs Docker
$env:RAG_DATABASE_URL = "postgresql://rag:rag@127.0.0.1:5432/rag"
python rag_chat.py --reindex
```

You can also point the URL at any PostgreSQL server that has pgvector available. The user needs permission to create the extension, or an administrator must create it first. Remove the variable (`Remove-Item Env:RAG_DATABASE_URL`) to go back to `index.json`.

- Indexing writes a table called `rag_chunks`, replacing it in one transaction, so a failed re-index keeps the old one. Each database holds one set of documents.
- The search is exact, with no approximate (HNSW) index, so it ranks chunks as the JSON store does. Very large collections would need one.
- The PostgreSQL tests run only when `RAG_TEST_DATABASE_URL` is set. They use their own table, `rag_test_chunks`.
- The evaluation always uses its own JSON index.

## Project layout

| File | Contents |
|---|---|
| `rag_core.py` | The pipeline: loading, chunking, indexing, retrieval and answering |
| `rag_chat.py` | Command-line chat built on `rag_core` |
| `rag_store.py` | Where the index is kept: JSON file or pgvector |
| `api.py` | REST API built on `rag_core` |
| `openapi.json` | API specification, written by `export_openapi.py` |
| `evaluation/` | Sample documents, questions and the evaluation script |
| `tests/` | Unit and API tests |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests replace the models with fakes, so they run without Ollama.

## Configuration

These constants are at the top of `rag_core.py`:

| Setting | Default | Meaning |
|---|---|---|
| `DOCS_DIR` | `docs` in the project folder | Folder that holds the documents |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama model used for embeddings |
| `CHAT_MODEL` | `llama3.2` | Ollama model used to write answers |
| `CHUNK_WORDS` | `250` | Chunk size, in words |
| `OVERLAP` | `50` | Words shared between neighbouring chunks |
| `TOP_K` | `4` | Chunks sent to the model per question |

## Design choices

- **Plain Python and numpy by default:** The index is a JSON file and similarity search is a matrix operation. This keeps the pipeline easy to read, with no database or framework to install. pgvector is available when a database is worth the extra setup.
- **Overlapping chunks:** The overlap reduces the chance that an answer is split across two chunks.
- **Grounded answers:** The prompt restricts the model to the retrieved text and asks for citations, which makes answers easier to check and cuts down on made-up details.
- **Local models:** Everything runs offline, so private documents stay on your machine. The trade-off is that a small model follows instructions such as "cite your source" less reliably.
- **Core separate from interfaces:** `rag_core.py` never prints or exits, so the command line, the API, the tests and the evaluation all use the same code.

## Limitations

- Reads `.txt`, `.md` and `.pdf` files only. PDFs must contain selectable text, because there is no OCR for scanned pages.
- Chunks by word count and ignores document structure such as headings.
- Rebuilds the whole index on `--reindex`, with no incremental updates.
- A small local model can miss details or misread sources, so check important answers against the cited text.
- No per-document access control or conversation memory yet.

## Roadmap

- [x] Evaluation set of test questions with expected answers, to measure retrieval and answer quality
- [x] REST API (FastAPI) with authentication and error handling
- [ ] More reliable citations, checked against the retrieved chunks
- [ ] Hybrid search (keyword plus vector) and reranking
- [ ] Incremental indexing of changed files
- [ ] Per-document access control
- [ ] Cloud variant using Azure OpenAI and Azure AI Search
