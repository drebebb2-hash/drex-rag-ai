# drex-rag-ai

**RAG document intelligence with cited answers** — FastAPI service that ingests documents (paste or file upload), retrieves the most relevant passages with dependency-free hashing embeddings + cosine search, and answers questions with sources. Plug in a Groq / OpenAI / Anthropic key for LLM answers, or run keyless in extractive demo mode.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Why I built this

Most RAG demos need a paid embedding API and a vector database before they answer a single question. This project shows the retrieval core — chunking, embeddings, ranking, citation — implemented from scratch with the Python standard library, behind a clean FastAPI API. Embeddings are deterministic MD5-hashed bag-of-words (+ bigrams), so results are stable across runs and the whole flow is testable offline.

## Architecture

```mermaid
flowchart LR
    U[User / UI] -->|POST /documents/text or /documents/file| API[FastAPI app]
    API --> STORE[(JSON document store)]
    U -->|POST /ask| API
    API --> SEARCH[Hashing embeddings<br/>+ cosine search]
    SEARCH --> STORE
    SEARCH -->|top-k chunks + citations| LLM{LLM key?}
    LLM -->|yes| GEN[Groq / OpenAI / Anthropic]
    LLM -->|no| DEMO[Extractive demo answer]
    GEN --> U
    DEMO --> U
```

## Quick start

```bash
git clone https://github.com/drebebb2-hash/drex-rag-ai.git
cd drex-rag-ai
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add an LLM key, or stay in demo mode
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000> — add a document, then ask a question.

### Docker

```bash
cp .env.example .env
docker compose up --build
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status + document count |
| `GET /` | Minimal web UI |
| `POST /documents/text` | Add a document from JSON `{title, content}` |
| `POST /documents/file` | Upload a `.txt`/`.md` file (multipart) |
| `GET /documents` | List documents |
| `POST /ask` | `{question, top_k}` → `{answer, citations[], mode}` |

```bash
curl -X POST localhost:8000/documents/text -H "Content-Type: application/json" \
  -d '{"title":"Company handbook","content":"Employees receive 20 days of annual leave. Leave requests go through the HR portal."}'
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave?","top_k":3}'
```

Every answer carries `citations` (document title, chunk id, relevance score, snippet) so responses can be verified against sources.

## LLM providers

Set any one key in `.env` — tried in order Groq → OpenAI → Anthropic:

- `GROQ_API_KEY` (+ optional `GROQ_MODEL`, default `llama-3.1-8b-instant`)
- `OPENAI_API_KEY` (+ optional `OPENAI_MODEL`, default `gpt-4o-mini`)
- `ANTHROPIC_API_KEY` (+ optional `ANTHROPIC_MODEL`, default `claude-3-5-haiku-latest`)

With no key, answers come from **extractive demo mode** (top passages quoted verbatim). Any provider error also falls back to demo mode instead of failing the request.

## Tests

```bash
python -m unittest discover -s tests -v
```

Covers chunking/overlap, embedding determinism + normalisation, retrieval ranking, citation output, and store persistence. CI runs compile checks + tests on every push.

## Design trade-offs & limitations

- **Embeddings at query time** keep the MVP dependency-free; chunks are re-embedded per question. For large corpora, persist vectors in pgvector/Chroma behind the same `DocumentStore` interface.
- Hashing embeddings beat keyword search on paraphrases only mildly — semantic models (hosted embeddings) are the natural upgrade path and slot into `embed()`.
- JSON store is single-process/single-node by design.

## Tech stack

Python 3.12 · FastAPI · Uvicorn · stdlib (`hashlib`, `math`, `urllib`) · Docker · GitHub Actions

## License

MIT — see [LICENSE](LICENSE).
