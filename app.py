import os
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Request, HTTPException
from fastapi.responses import JSONResponse

from models import QueryRequest, QueryResponse, UploadResponse
from ingest import process_document
from vector_store import add_to_index
from retrieval import retrieve_chunks
from llm import generate_answer
from predefined_answers import get_predefined_answer
from utils import is_rate_limited, timer_ms, logger

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAG Question Answering System",
    description="Upload documents and ask questions answered via Retrieval-Augmented Generation.",
    version="1.0.0",
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


# ---------------------------------------------------------------------------
# Background task: ingest a document into the vector store
# ---------------------------------------------------------------------------

def ingest_document(filepath: str):
    """
    Background task that runs after a file is uploaded.
    Pipeline: extract text → chunk → embed → store in FAISS
    """
    try:
        logger.info(f"[Background] Starting ingestion for: {filepath}")
        chunks, embeddings = process_document(filepath)
        add_to_index(embeddings, chunks)
        logger.info(f"[Background] Ingestion complete. {len(chunks)} chunks stored.")
    except Exception as e:
        logger.error(f"[Background] Ingestion failed for {filepath}: {e}")


# ---------------------------------------------------------------------------
# POST /upload
# ---------------------------------------------------------------------------

@app.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Accept a PDF or TXT file, save it locally, and trigger background ingestion.
    Returns 202 Accepted immediately — processing happens asynchronously.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    save_path = UPLOAD_DIR / file.filename
    contents = await file.read()
    with open(save_path, "wb") as f:
        f.write(contents)

    logger.info(f"File uploaded: {file.filename} ({len(contents)} bytes) → {save_path}")

    # Queue the ingestion pipeline as a background task
    background_tasks.add_task(ingest_document, str(save_path))

    return UploadResponse(
        message="File uploaded successfully. Processing in background.",
        filename=file.filename,
    )


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest):
    """
    Answer a question using the RAG pipeline:
      1. Rate-limit check
      2. Embed the query
      3. Retrieve top-k relevant chunks from FAISS
      4. Generate an answer via LLM
      5. Return answer + retrieved chunks + latency
    """
    # --- Rate limiting ---
    client_ip = request.client.host
    if is_rate_limited(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Max 10 requests per minute.",
        )

    start_ms = timer_ms()

    logger.info(f"Query received from {client_ip}: '{body.query}'")

    # Check predefined answers first — return immediately if matched
    predefined = get_predefined_answer(body.query)
    if predefined:
        logger.info("Returning predefined answer.")
        return QueryResponse(
            answer=predefined,
            retrieved_chunks=[],
            latency_ms=round(timer_ms() - start_ms, 2),
        )

    # Step 1: retrieve relevant chunks
    chunks = retrieve_chunks(body.query, top_k=3)

    if not chunks:
        return QueryResponse(
            answer="No documents have been indexed yet. Please upload a document first.",
            retrieved_chunks=[],
            latency_ms=round(timer_ms() - start_ms, 2),
        )

    # Step 2: generate answer from LLM
    answer = generate_answer(body.query, chunks)

    latency = round(timer_ms() - start_ms, 2)
    logger.info(f"Query answered in {latency} ms")

    return QueryResponse(
        answer=answer,
        retrieved_chunks=chunks,
        latency_ms=latency,
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}
