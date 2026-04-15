import logging
from typing import List

from ingest import get_embedding_model
from vector_store import search

logger = logging.getLogger(__name__)


def retrieve_chunks(query: str, top_k: int = 3) -> List[str]:
    """
    Convert the query to an embedding and retrieve the top_k most relevant chunks.

    Steps:
      1. Encode the query string using the same model used during ingestion.
      2. Call the FAISS similarity search.
      3. Return only the chunk texts (distances are logged but not returned).
    """
    logger.info(f"Retrieving top {top_k} chunks for query: '{query}'")

    # Step 1: embed the query
    model = get_embedding_model()
    query_embedding = model.encode([query], convert_to_numpy=True).astype("float32")

    # Step 2: search the vector store
    results = search(query_embedding, top_k=top_k)

    if not results:
        logger.warning("No chunks retrieved — index may be empty.")
        return []

    # Step 3: log and return chunk texts
    chunks = []
    for i, (chunk, distance) in enumerate(results):
        logger.info(f"  Chunk {i + 1} (L2 distance={distance:.4f}): {chunk[:80]}...")
        chunks.append(chunk)

    return chunks
