# RAG Question Answering System

A fully transparent Retrieval-Augmented Generation (RAG) system built with FastAPI.
No hidden pipelines — every step is explicit and readable.

---

## Architecture

```
User
 │
 ├─ POST /upload  ──► save file ──► BackgroundTask
 │                                       │
 │                              extract text (PDF/TXT)
 │                                       │
 │                              chunk text (500 chars, 100 overlap)
 │                                       │
 │                              embed chunks (all-MiniLM-L6-v2)
 │                                       │
 │                              store in FAISS index (disk)
 │
 └─ POST /query  ──► rate limit check
                          │
                     embed query
                          │
                     FAISS similarity search (top 3)
                          │
                     build prompt manually
                          │
                     call LLM (OpenAI / Ollama)
                          │
                     return answer + chunks + latency
```

### File Breakdown

| File | Responsibility |
|------|---------------|
| `app.py` | FastAPI routes, background task wiring |
| `ingest.py` | Text extraction, chunking, embedding generation |
| `vector_store.py` | FAISS index init, add, search, persist/load |
| `retrieval.py` | Query embedding + similarity search orchestration |
| `llm.py` | Prompt construction + LLM call (OpenAI or Ollama) |
| `models.py` | Pydantic request/response schemas |
| `utils.py` | Rate limiter, timer helpers, logger |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

For OpenAI (default):
```bash
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-3.5-turbo   # optional
```

For local Ollama (no API key needed):
```bash
export LLM_BACKEND=ollama
export OLLAMA_MODEL=llama3           # optional
export OLLAMA_BASE_URL=http://localhost:11434  # optional
```

### 3. Run the server

```bash
uvicorn app:app --reload --port 8000
```

---

## API Usage

### Upload a document

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@/path/to/document.pdf"
```

Response (202 Accepted):
```json
{
  "message": "File uploaded successfully. Processing in background.",
  "filename": "document.pdf"
}
```

Processing happens asynchronously. Wait a few seconds before querying.

### Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic of the document?"}'
```

Response:
```json
{
  "answer": "The document discusses ...",
  "retrieved_chunks": ["chunk 1 text...", "chunk 2 text...", "chunk 3 text..."],
  "latency_ms": 342.5
}
```

### Health check

```bash
curl http://localhost:8000/health
```

---

## How the RAG Pipeline Works

1. **Ingestion** — When you upload a file, the text is extracted (PyPDF2 for PDFs, plain read for TXT).

2. **Chunking** — The text is split into 500-character windows with 100-character overlap so context isn't lost at boundaries.

3. **Embedding** — Each chunk is encoded into a 384-dimensional vector using `all-MiniLM-L6-v2` from sentence-transformers.

4. **Storage** — Vectors are added to a FAISS `IndexFlatL2` index and saved to disk (`faiss_index.bin` + `chunks.json`).

5. **Retrieval** — At query time, the question is embedded with the same model, then FAISS returns the 3 nearest chunks by L2 distance.

6. **Generation** — The retrieved chunks are injected into a manually constructed prompt and sent to the LLM. The model is instructed to answer only from the context, or say "I don't know".

---

## Rate Limiting

10 requests per minute per IP address using an in-memory sliding window.
Exceeding the limit returns HTTP 429.

---

## Logging

All key events are logged to stdout:
- File uploads (name, size)
- Chunk counts per document
- Retrieved chunks per query (with L2 distances)
- Query latency
- Background task status
