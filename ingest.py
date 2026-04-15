import os
import logging
from typing import List

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_text_from_txt(filepath: str) -> str:
    """Read plain text from a .txt file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text_from_pdf(filepath: str) -> str:
    """
    Extract text from a PDF using PyPDF2.
    Iterates over every page and concatenates the text.
    """
    try:
        import PyPDF2
    except ImportError:
        raise RuntimeError("PyPDF2 is required for PDF parsing. Run: pip install PyPDF2")

    text_parts = []
    with open(filepath, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
            logger.debug(f"Extracted page {page_num + 1} ({len(page_text)} chars)")

    return "\n".join(text_parts)


def extract_text(filepath: str) -> str:
    """Dispatch to the correct extractor based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(filepath)
    elif ext == ".txt":
        return extract_text_from_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks.

    - chunk_size:    maximum number of characters per chunk
    - chunk_overlap: number of characters shared between consecutive chunks

    The function slides a window over the text:
      start=0 → end=chunk_size
      start=chunk_size-overlap → end=2*chunk_size-overlap
      ...
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Advance by (chunk_size - overlap) so the next chunk shares `overlap` chars
        start += chunk_size - chunk_overlap

    logger.info(f"Text split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


# ---------------------------------------------------------------------------
# Embedding generation
# ---------------------------------------------------------------------------

def get_embedding_model():
    """
    Load the sentence-transformers model once and cache it.
    Uses all-MiniLM-L6-v2 — a lightweight but effective model.
    """
    from sentence_transformers import SentenceTransformer
    if not hasattr(get_embedding_model, "_model"):
        logger.info("Loading sentence-transformer model (all-MiniLM-L6-v2)...")
        get_embedding_model._model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Model loaded.")
    return get_embedding_model._model


def generate_embeddings(chunks: List[str]):
    """
    Generate a 2-D numpy array of embeddings, one row per chunk.
    Shape: (num_chunks, embedding_dim)
    """
    import numpy as np
    model = get_embedding_model()
    # encode() returns a numpy array of shape (n, dim)
    embeddings = model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    logger.info(f"Generated embeddings: shape={embeddings.shape}")
    return embeddings.astype("float32")  # FAISS requires float32


# ---------------------------------------------------------------------------
# Full pipeline: file → chunks + embeddings
# ---------------------------------------------------------------------------

def process_document(filepath: str):
    """
    End-to-end ingestion pipeline:
      1. Extract text
      2. Chunk text
      3. Generate embeddings
    Returns (chunks, embeddings).
    """
    logger.info(f"Processing document: {filepath}")
    text = extract_text(filepath)
    logger.info(f"Extracted {len(text)} characters from {os.path.basename(filepath)}")

    chunks = chunk_text(text)
    embeddings = generate_embeddings(chunks)
    return chunks, embeddings
