import os
import json
import logging
import numpy as np
from typing import List, Tuple

logger = logging.getLogger(__name__)

# Paths for persisting the FAISS index and chunk metadata
INDEX_PATH = "faiss_index.bin"
CHUNKS_PATH = "chunks.json"

# Module-level cache so we don't reload from disk on every query
_index = None
_chunks: List[str] = []


def _get_faiss():
    """Import faiss lazily so the module can be imported without it installed."""
    try:
        import faiss
        return faiss
    except ImportError:
        raise RuntimeError("faiss-cpu is required. Run: pip install faiss-cpu")


# ---------------------------------------------------------------------------
# Index initialisation
# ---------------------------------------------------------------------------

def init_index(embedding_dim: int):
    """
    Create a new flat L2 FAISS index.
    IndexFlatL2 performs exact nearest-neighbour search using Euclidean distance.
    """
    faiss = _get_faiss()
    index = faiss.IndexFlatL2(embedding_dim)
    logger.info(f"Initialised new FAISS IndexFlatL2 (dim={embedding_dim})")
    return index


# ---------------------------------------------------------------------------
# Add vectors
# ---------------------------------------------------------------------------

def add_to_index(embeddings: np.ndarray, chunks: List[str]):
    """
    Add new embeddings and their corresponding text chunks to the store.
    Appends to any existing data so multiple uploads accumulate.
    """
    global _index, _chunks

    faiss = _get_faiss()

    # Load existing index from disk if it exists and we don't have it in memory
    if _index is None:
        if os.path.exists(INDEX_PATH):
            _index = faiss.read_index(INDEX_PATH)
            logger.info(f"Loaded existing FAISS index from {INDEX_PATH} ({_index.ntotal} vectors)")
        else:
            embedding_dim = embeddings.shape[1]
            _index = init_index(embedding_dim)

    # Load existing chunks
    if not _chunks and os.path.exists(CHUNKS_PATH):
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            _chunks = json.load(f)
        logger.info(f"Loaded {len(_chunks)} existing chunks from {CHUNKS_PATH}")

    # Add new vectors to the index
    _index.add(embeddings)
    _chunks.extend(chunks)

    logger.info(f"Added {len(chunks)} chunks. Total vectors in index: {_index.ntotal}")

    # Persist to disk
    save_index()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_index():
    """Write the FAISS index and chunk list to disk."""
    faiss = _get_faiss()
    faiss.write_index(_index, INDEX_PATH)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(_chunks, f, ensure_ascii=False)
    logger.info(f"Index saved to {INDEX_PATH}, chunks saved to {CHUNKS_PATH}")


def load_index():
    """Load the FAISS index and chunks from disk into the module cache."""
    global _index, _chunks
    faiss = _get_faiss()

    if not os.path.exists(INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
        logger.warning("No persisted index found. Upload documents first.")
        return

    _index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        _chunks = json.load(f)

    logger.info(f"Index loaded: {_index.ntotal} vectors, {len(_chunks)} chunks")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(query_embedding: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
    """
    Find the top_k most similar chunks to the query embedding.

    Returns a list of (chunk_text, distance) tuples sorted by ascending distance
    (lower = more similar for L2).
    """
    global _index, _chunks

    # Ensure index is loaded
    if _index is None:
        load_index()

    if _index is None or _index.ntotal == 0:
        logger.warning("FAISS index is empty. No results returned.")
        return []

    # query_embedding must be shape (1, dim) for FAISS
    query_vec = query_embedding.reshape(1, -1).astype("float32")

    # D = distances, I = indices (both shape (1, top_k))
    distances, indices = _index.search(query_vec, min(top_k, _index.ntotal))

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:   # FAISS returns -1 when fewer results than top_k exist
            continue
        results.append((_chunks[idx], float(dist)))
        logger.debug(f"Retrieved chunk idx={idx}, distance={dist:.4f}")

    return results
